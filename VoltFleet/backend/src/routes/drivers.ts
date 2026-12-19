import { Router } from 'express';
import { z } from 'zod';
import { supabaseAdmin } from '../config/supabase.js';
import { requireAuth, requireManager } from '../middleware/auth.js';
import { validateBody } from '../middleware/validate.js';

export const driverRouter = Router();

const createDriverSchema = z.object({
  fullName: z.string().trim().min(2).max(120),
  driverId: z.string().trim().min(2).max(40).optional(),
  phone: z.string().trim().min(7).max(30),
  email: z.string().trim().email().max(160).optional(),
  password: z.string().min(8).max(128),
  vehicleId: z.string().uuid().optional(),
});

driverRouter.post(
  '/',
  requireAuth,
  requireManager,
  validateBody(createDriverSchema),
  async (req, res) => {
    const companyId = (req as typeof req & { companyId: string }).companyId;
    const body = req.body as z.infer<typeof createDriverSchema>;
    const driverId = body.driverId?.toUpperCase() || `DRV-${Date.now().toString().slice(-6)}`;

    const email =
      body.email ||
      `${driverId.toLowerCase().replace(/[^a-z0-9]/g, '')}-${companyId.slice(0, 8)}@drivers.voltfleet.local`;

    const { data: authData, error: authError } = await supabaseAdmin.auth.admin.createUser({
      email,
      password: body.password,
      email_confirm: true,
      user_metadata: { role: 'driver' },
    });

    if (authError || !authData.user) {
      res.status(409).json({ ok: false, error: 'Could not create the driver account.' });
      return;
    }

    const { data, error } = await supabaseAdmin.rpc('create_company_driver', {
      p_requesting_user_id: req.authUser!.id,
      p_company_id: companyId,
      p_user_id: authData.user.id,
      p_full_name: body.fullName,
      p_email: email,
      p_phone: body.phone,
      p_driver_id: driverId,
      p_vehicle_id: body.vehicleId || null,
    });

    if (error) {
      await supabaseAdmin.auth.admin.deleteUser(authData.user.id);
      res.status(409).json({ ok: false, error: 'Could not create the driver account.' });
      return;
    }

    res.status(201).json({ ok: true, driver: data });
  }
);

driverRouter.get('/', requireAuth, requireManager, async (req, res) => {
  const companyId = (req as typeof req & { companyId: string }).companyId;
  const { data, error } = await supabaseAdmin
    .from('company_members')
    .select(`
      user_id,
      status,
      profiles:user_id (full_name, email, phone),
      driver_credentials!inner (driver_id)
    `)
    .eq('company_id', companyId)
    .eq('role', 'driver');

  if (error) {
    res.status(500).json({ ok: false, error: 'Could not load drivers.' });
    return;
  }
  res.json({ ok: true, drivers: data });
});
