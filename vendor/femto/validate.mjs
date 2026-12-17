// validate.mjs — the config-shape ORACLE (lane 3's ground truth, and the centre gate's independent re-check).
// An exact, deterministic validator for the fields of a package manifest that a build step depends on.
// It is NOT a femto: the femto only guesses its verdict from shape tokens; the gate re-runs this and refuses a wrong guess
// (Gary W. Floyd's DSI rule: the maker is never the verifier). Pure and total: never throws.
export const DEFECTS = Object.freeze(['ok', 'bad-json', 'no-name', 'bad-name', 'no-version', 'bad-version', 'bad-scripts', 'bad-deps', 'bad-type']);

const NAME = /^(@[a-z0-9~-][a-z0-9._~-]*\/)?[a-z0-9~-][a-z0-9._~-]*$/;
const SEMVER = /^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(-[0-9A-Za-z-]+(\.[0-9A-Za-z-]+)*)?(\+[0-9A-Za-z-]+(\.[0-9A-Za-z-]+)*)?$/;
const isObj = (x) => typeof x === 'object' && x !== null && !Array.isArray(x);
const allStrings = (o) => Object.values(o).every((v) => typeof v === 'string');

/** validate(text) → the first defect found, in a fixed order, or 'ok' */
export function validate(text) {
  let m;
  try { m = JSON.parse(text); } catch { return 'bad-json'; }
  if (!isObj(m)) return 'bad-json';
  if (!('name' in m)) return 'no-name';
  if (typeof m.name !== 'string' || m.name.length > 214 || !NAME.test(m.name)) return 'bad-name';
  if (!('version' in m)) return 'no-version';
  if (typeof m.version !== 'string' || !SEMVER.test(m.version)) return 'bad-version';
  if ('scripts' in m && !(isObj(m.scripts) && allStrings(m.scripts))) return 'bad-scripts';
  for (const k of ['dependencies', 'devDependencies']) if (k in m && !(isObj(m[k]) && allStrings(m[k]))) return 'bad-deps';
  if ('type' in m && m.type !== 'module' && m.type !== 'commonjs') return 'bad-type';
  return 'ok';
}
