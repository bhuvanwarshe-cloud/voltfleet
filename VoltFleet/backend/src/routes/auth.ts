import { Router } from 'express';
import rateLimit from 'express-rate-limit';
import { z } from 'zod';
import { supabaseAdmin, supabaseAnon } from '../config/supabase.js';
import { requireAuth } from '../middleware/auth.js';
import { validateBody } from '../middleware/validate.js';

export const authRouter = Router();

const loginLimiter = rateLimit({
  windowMs: 15 * 60 * 1000,
  limit: 10,
  standardHeaders: 'draft-8',
  legacyHeaders: false,
  message: { ok: false, error: 'Authentication temporarily unavailable.' },
});

authRouter.post(
  '/driver-login',
  loginLimiter,
  validateBody(z.object({
    companyId: z.string().trim().min(3).max(30),
    driverId: z.string().trim().min(2).max(40),
    password: z.string().min(8).max(128),
  })),
  async (req, res) => {
    const { companyId, driverId, password } = req.body as {
      companyId: string;
      driverId: string;
      password: string;
    };

    const { data: company } = await supabaseAdmin
      .from('companies')
      .select('id')
      .eq('company_id', companyId.toUpperCase())
      .maybeSingle();

    if (!company) {
      res.status(401).json({ ok: false, error: 'Invalid credentials.' });
      return;
    }

    const { data: credential } = await supabaseAdmin
      .from('driver_credentials')
      .select('user_id')
      .eq('company_id', company.id)
      .eq('driver_id', driverId.toUpperCase())
      .maybeSingle();

    if (!credential) {
      res.status(401).json({ ok: false, error: 'Invalid credentials.' });
      return;
    }

    const { data: membership } = await supabaseAdmin
      .from('company_members')
      .select('role, status')
      .eq('company_id', company.id)
      .eq('user_id', credential.user_id)
      .maybeSingle();

    if (!membership || membership.role !== 'driver' || membership.status !== 'active') {
      res.status(401).json({ ok: false, error: 'Invalid credentials.' });
      return;
    }

    const { data: profile } = await supabaseAdmin
      .from('profiles')
      .select('email')
      .eq('id', credential.user_id)
      .maybeSingle();

    if (!profile?.email) {
      res.status(401).json({ ok: false, error: 'Invalid credentials.' });
      return;
    }

    const { data, error } = await supabaseAnon.auth.signInWithPassword({
      email: profile.email,
      password,
    });

    if (error || !data.session) {
      res.status(401).json({ ok: false, error: 'Invalid credentials.' });
      return;
    }

    res.json({
      ok: true,
      session: data.session,
      user: {
        id: data.user.id,
        role: 'driver',
        companyId,
        driverId: driverId.toUpperCase(),
      },
    });
  }
);

const registrationSchema = z.object({
  companyName: z.string().trim().min(2).max(120),
  companyEmail: z.string().trim().email().max(160),
  companyPhone: z.string().trim().min(7).max(30),
  address: z.string().trim().min(5).max(240),
  city: z.string().trim().min(2).max(80),
  state: z.string().trim().min(2).max(80),
  country: z.string().trim().min(2).max(80),
  companyType: z.string().trim().min(2).max(80),
  fleetSize: z.number().int().min(1).max(100000),
  gstNumber: z.string().trim().max(30).optional().or(z.literal('')),
  managerFullName: z.string().trim().min(2).max(120),
  managerEmail: z.string().trim().email().max(160),
  managerPhone: z.string().trim().min(7).max(30),
});

authRouter.post(
  '/complete-company-registration',
  requireAuth,
  validateBody(registrationSchema),
  async (req, res) => {
    const user = req.authUser!;
    const body = req.body as z.infer<typeof registrationSchema>;

    const { data, error } = await supabaseAdmin.rpc('complete_company_registration', {
      p_user_id: user.id,
      p_company_name: body.companyName,
      p_company_email: body.companyEmail,
      p_company_phone: body.companyPhone,
      p_address: body.address,
      p_city: body.city,
      p_state: body.state,
      p_country: body.country,
      p_company_type: body.companyType,
      p_fleet_size: body.fleetSize,
      p_gst_number: body.gstNumber || null,
      p_manager_full_name: body.managerFullName,
      p_manager_email: body.managerEmail,
      p_manager_phone: body.managerPhone,
    });

    if (error) {
      const duplicate = error.message.toLowerCase().includes('already');
      res.status(duplicate ? 409 : 400).json({
        ok: false,
        error: duplicate ? 'This company or manager account is already registered.' : 'Could not complete company registration.',
      });
      return;
    }

    res.status(201).json({ ok: true, company: data });
  }
);
