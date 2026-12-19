import cors from 'cors';
import 'dotenv/config';
import express from 'express';
import helmet from 'helmet';
import { authRouter } from './routes/auth.js';
import { companyRouter } from './routes/company.js';
import { driverRouter } from './routes/drivers.js';

const app = express();
const port = Number(process.env.PORT || 4000);

app.use(helmet());
app.use(cors({
  origin: process.env.FRONTEND_URL?.split(',').map((value) => value.trim()) || true,
}));
app.use(express.json({ limit: '100kb' }));

app.get('/api/health', (_req, res) => {
  res.json({ ok: true });
});

app.use('/api/auth', authRouter);
app.use('/api/company', companyRouter);
app.use('/api/drivers', driverRouter);

app.use((_req, res) => {
  res.status(404).json({ ok: false, error: 'Endpoint not found.' });
});

app.listen(port, () => {
  console.log(`VoltFleet API listening on port ${port}`);
});
