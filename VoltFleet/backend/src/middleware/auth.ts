import type { NextFunction, Request, Response } from 'express';
import { supabaseAdmin } from '../config/supabase.js';

export async function requireAuth(req: Request, res: Response, next: NextFunction) {
  const token = req.headers.authorization?.match(/^Bearer (.+)$/)?.[1];
  if (!token) {
    res.status(401).json({ ok: false, error: 'Authentication required.' });
    return;
  }

  const { data, error } = await supabaseAdmin.auth.getUser(token);
  if (error || !data.user) {
    res.status(401).json({ ok: false, error: 'Authentication required.' });
    return;
  }

  req.authUser = data.user;
  next();
}

export async function requireManager(req: Request, res: Response, next: NextFunction) {
  const user = req.authUser;
  if (!user) {
    res.status(401).json({ ok: false, error: 'Authentication required.' });
    return;
  }

  const { data, error } = await supabaseAdmin
    .from('company_members')
    .select('company_id, role, status')
    .eq('user_id', user.id)
    .eq('status', 'active')
    .maybeSingle();

  if (error || !data || data.role !== 'company_manager') {
    res.status(403).json({ ok: false, error: 'Manager access required.' });
    return;
  }

  (req as Request & { companyId: string }).companyId = data.company_id;
  next();
}
