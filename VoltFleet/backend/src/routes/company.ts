import { Router } from 'express';
import { supabaseAdmin } from '../config/supabase.js';
import { requireAuth, requireManager } from '../middleware/auth.js';

export const companyRouter = Router();

companyRouter.get('/me', requireAuth, requireManager, async (req, res) => {
  const companyId = (req as typeof req & { companyId: string }).companyId;
  const { data, error } = await supabaseAdmin
    .from('companies')
    .select('*')
    .eq('id', companyId)
    .maybeSingle();

  if (error || !data) {
    res.status(404).json({ ok: false, error: 'Company not found.' });
    return;
  }

  res.json({ ok: true, company: data });
});
