import 'dotenv/config.js';
import express from 'express';
import cors from 'cors';
import multer from 'multer';
import Replicate from 'replicate';
import sharp from 'sharp';

const app = express();
app.use(cors());
console.log('>> Using Replicate JS client + PNG re-encode + Blob upload');

const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 15 * 1024 * 1024 } // 15MB
});

const replicate = new Replicate({ auth: process.env.REPLICATE_API_TOKEN });
const MODEL_VERSION = 'ba5ab694a9df055fa469e55eeab162cc288039da0abd8b19d956980cc3b49f6d';

function clampWH(meta) {
  // güvenli yan: geniş görüntülerde 1024’e kadar kıs (model zaten 512 tabanlı)
  const MAX = 2048;
  if (!meta?.width || !meta?.height) return null;
  if (meta.width <= MAX && meta.height <= MAX) return null;
  const scale = Math.min(MAX / meta.width, MAX / meta.height);
  return { width: Math.round(meta.width * scale), height: Math.round(meta.height * scale) };
}

app.get('/health', (_req, res) => res.json({ ok: true }));

app.post('/predict',
  upload.fields([{ name: 'mom', maxCount: 1 }, { name: 'dad', maxCount: 1 }]),
  async (req, res) => {
    try {
      console.log('POST /predict');
      const gender = String((req.body?.gender || 'girl')).toLowerCase();
      const mom = req.files?.mom?.[0];
      const dad = req.files?.dad?.[0];
      if (!mom || !dad) return res.status(400).json({ error: 'mom and dad images are required' });

      console.log('MOM size:', mom.buffer?.length, 'bytes; DAD size:', dad.buffer?.length, 'bytes');

      // 1) PNG'ye re-encode (EXIF/bozuk JPEG varyantlarını düzler)
      const momImg = sharp(mom.buffer);
      const dadImg = sharp(dad.buffer);

      const momMeta = await momImg.metadata();
      const dadMeta = await dadImg.metadata();

      const momResize = clampWH(momMeta);
      const dadResize = clampWH(dadMeta);

      const momPng = await (momResize ? momImg.resize(momResize).png() : momImg.png()).toBuffer();
      const dadPng = await (dadResize ? dadImg.resize(dadResize).png() : dadImg.png()).toBuffer();

      console.log('PNG sizes -> mom:', momPng.length, 'dad:', dadPng.length);

      // 2) Blob olarak gönder
      const momBlob = new Blob([momPng], { type: 'image/png' });
      const dadBlob = new Blob([dadPng], { type: 'image/png' });

      // baby-mystic: image = DAD (erkek), image2 = MOM (kadın)
      const prediction = await replicate.predictions.create({
        version: MODEL_VERSION,
        input: { image: dadBlob, image2: momBlob, gender }
      });

      return res.json({ id: prediction.id, status: prediction.status, urls: prediction.urls });
    } catch (e) {
      try {
        const status = e?.response?.status || 500;
        const text = e?.response ? await e.response.text() : String(e.message || e);
        console.error('predict error:', status, text);
        return res.status(status).json({ error: text });
      } catch {
        console.error('predict error:', e);
        return res.status(500).json({ error: String(e.message || e) });
      }
    }
  }
);

app.get('/predict/:id', async (req, res) => {
  try {
    const pred = await replicate.predictions.get(req.params.id);
    return res.json(pred);
  } catch (e) {
    console.error('get error:', e);
    return res.status(500).json({ error: String(e.message || e) });
  }
});

const PORT = process.env.PORT || 8787;
app.listen(PORT, () => console.log(`API ready on :${PORT}`));
