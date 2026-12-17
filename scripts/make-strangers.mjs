// make-strangers.mjs — write the three stranger sets for claim D4 into data/stranger/, ONCE, before the seal. They stand in
// for what a stranger brings: their own schema (or none) and their own examples. No model is trained on them before the
// seal; the sealed run is the first time any of them meets the network.
//   node scripts/make-strangers.mjs
import { writeFileSync, mkdirSync, existsSync } from 'node:fs';
import { mulberry32 } from '../vendor/stitch/kernel.mjs';

if (existsSync('data/stranger/invoice.json')) { console.error('the stranger sets exist already: they are written once'); process.exit(1); }
const rng = mulberry32(424242), pick = (a) => a[Math.floor(rng() * a.length)], int = (a, b) => a + Math.floor(rng() * (b - a + 1));
mkdirSync('data/stranger', { recursive: true });

// 1 · an invoice line, with the stranger's own JSON Schema
const invoiceSchema = {
  type: 'object',
  properties: {
    sku: { type: 'string', pattern: '^[A-Z]{3}-[0-9]{4}$' },
    qty: { type: 'integer', minimum: 1, maximum: 50 },
    unit: { enum: ['each', 'box', 'kg'] },
    price: { type: 'number', minimum: 1, maximum: 150, multipleOf: 0.1 },
    tax: { enum: ['standard', 'reduced', 'zero'] },
    discount: { type: 'integer', minimum: 0, maximum: 30 },
  },
  required: ['sku', 'qty', 'unit', 'price', 'tax'],
};
const inv = [];
for (let i = 0; i < 400; i++) {
  const food = rng() < 0.4, unit = food ? pick(['kg', 'box']) : pick(['each', 'box']);
  const o = { sku: (food ? pick(['FOD', 'VEG', 'DRY']) : pick(['HWR', 'OFF', 'ELC', 'TLS'])) + '-' + String(int(0, 9999)).padStart(4, '0'), qty: unit === 'kg' ? int(1, 12) : int(1, 50), unit, price: Math.round((food ? 1 + rng() * 19 : 5 + rng() * 140) * 10) / 10, tax: food ? pick(['reduced', 'zero']) : 'standard' };
  if (o.qty >= 20) o.discount = pick([5, 10, 15]);
  inv.push(JSON.stringify(o));
}
writeFileSync('data/stranger/invoice.json', JSON.stringify({ name: 'invoice', kind: 'json', source: JSON.stringify(invoiceSchema, null, 1), examples: inv.join('\n') }, null, 1) + '\n');

// 2 · a recipe card, with NO schema: the schema is read off the examples
const words = ['quick', 'lemon', 'garlic', 'pasta', 'green', 'curry', 'bean', 'stew', 'rice', 'soup', 'herb', 'tofu', 'salad', 'roast', 'chili'];
const rec = [];
for (let i = 0; i < 400; i++) {
  const vegan = rng() < 0.5, minutes = pick([10, 15, 20, 25, 30, 45, 60, 90]);
  const tags = []; if (minutes <= 20) tags.push('quick'); if (vegan) tags.push('vegan'); if (rng() < 0.3) tags.push('spicy');
  const o = { title: `${pick(words)} ${pick(words)}${rng() < 0.4 ? ' ' + pick(words) : ''}`, serves: int(1, 8), minutes, vegan, difficulty: minutes >= 45 ? 'hard' : minutes >= 25 ? 'medium' : 'easy', tags };
  rec.push(JSON.stringify(o));
}
writeFileSync('data/stranger/recipe.json', JSON.stringify({ name: 'recipe', kind: 'json', source: '', examples: rec.join('\n') }, null, 1) + '\n');

// 3 · a SQL query from a code template
const tpl = 'SELECT {{idents:1-3}} FROM {{ident:3-9}} WHERE {{ident:2-8}} {{one:=|>|<|>=}} {{int:0-999}} ORDER BY {{ident:2-8}} {{one:ASC|DESC}} LIMIT {{int:1-100}};';
const tables = { users: ['id', 'name', 'age', 'email', 'city'], orders: ['id', 'total', 'status', 'userId', 'placed'], items: ['id', 'sku', 'price', 'stock', 'weight'], events: ['id', 'kind', 'at', 'userId', 'score'] };
const sql = [];
for (let i = 0; i < 400; i++) {
  const t = pick(Object.keys(tables)), cols = tables[t], k = int(1, 3), sel = [];
  while (sel.length < k) { const c = pick(cols); if (!sel.includes(c)) sel.push(c); }
  const where = pick(cols.filter((c) => c !== 'name' && c !== 'email' && c !== 'city' && c !== 'status' && c !== 'kind' && c !== 'sku'));
  sql.push(`SELECT ${sel.join(', ')} FROM ${t} WHERE ${where} ${pick(['=', '>', '<', '>='])} ${int(0, 999)} ORDER BY ${pick(sel)} ${pick(['ASC', 'DESC'])} LIMIT ${pick([10, 20, 50, 100])};`);
}
writeFileSync('data/stranger/sql.json', JSON.stringify({ name: 'sql', kind: 'template', source: tpl, examples: sql.join('\n') }, null, 1) + '\n');
console.log('data/stranger: invoice (own schema), recipe (no schema), sql (template) · 400 examples each');
