/**
 * Minimal runtime validator combinators with static type inference. Strict by default:
 * unknown object keys are errors, numbers must be finite. Zero dependencies so the
 * same validators run in Node, Vitest and browser workers.
 */

export interface Schema<T> {
  readonly kind: string;
  check(v: unknown, path: string, errs: string[]): void;
  /** Phantom type carrier (never set). */
  readonly _t?: T;
}
export interface OptionalSchema<T> extends Schema<T | undefined> {
  readonly optional: true;
}
export type Infer<S> = S extends Schema<infer T> ? T : never;

type Shape = Record<string, Schema<unknown>>;
type OptKeys<S extends Shape> = { [K in keyof S]: S[K] extends OptionalSchema<unknown> ? K : never }[keyof S];
type Simplify<T> = { [K in keyof T]: T[K] } & {};
export type ObjectOf<S extends Shape> = Simplify<
  { [K in Exclude<keyof S, OptKeys<S>>]: Infer<S[K]> } & { [K in OptKeys<S>]?: Exclude<Infer<S[K]>, undefined> }
>;

const mk = <T>(kind: string, check: (v: unknown, path: string, errs: string[]) => void): Schema<T> => ({ kind, check });

export const num = (opts: { min?: number; max?: number; gt?: number } = {}): Schema<number> =>
  mk('number', (v, p, e) => {
    if (typeof v !== 'number' || v !== v || v === Infinity || v === -Infinity) return void e.push(`${p}: expected finite number`);
    if (opts.min !== undefined && v < opts.min) e.push(`${p}: ${v} < min ${opts.min}`);
    if (opts.max !== undefined && v > opts.max) e.push(`${p}: ${v} > max ${opts.max}`);
    if (opts.gt !== undefined && !(v > opts.gt)) e.push(`${p}: ${v} must be > ${opts.gt}`);
  });

export const int = (opts: { min?: number; max?: number } = {}): Schema<number> =>
  mk('integer', (v, p, e) => {
    if (typeof v !== 'number' || Math.floor(v) !== v || v === Infinity || v === -Infinity) return void e.push(`${p}: expected integer`);
    if (opts.min !== undefined && v < opts.min) e.push(`${p}: ${v} < min ${opts.min}`);
    if (opts.max !== undefined && v > opts.max) e.push(`${p}: ${v} > max ${opts.max}`);
  });

export const bool = (): Schema<boolean> => mk('boolean', (v, p, e) => void (typeof v !== 'boolean' && e.push(`${p}: expected boolean`)));

export const str = (opts: { pattern?: RegExp; min?: number } = {}): Schema<string> =>
  mk('string', (v, p, e) => {
    if (typeof v !== 'string') return void e.push(`${p}: expected string`);
    if (opts.min !== undefined && v.length < opts.min) e.push(`${p}: string shorter than ${opts.min}`);
    if (opts.pattern && !opts.pattern.test(v)) e.push(`${p}: "${v}" does not match ${opts.pattern}`);
  });

export const lit = <const T extends readonly (string | number | boolean | null)[]>(...values: T): Schema<T[number]> =>
  mk('literal', (v, p, e) => void (!values.includes(v as never) && e.push(`${p}: expected one of ${JSON.stringify(values)}`)));

export const arr = <T>(item: Schema<T>, opts: { min?: number; max?: number; len?: number } = {}): Schema<T[]> =>
  mk('array', (v, p, e) => {
    if (!Array.isArray(v)) return void e.push(`${p}: expected array`);
    if (opts.len !== undefined && v.length !== opts.len) e.push(`${p}: length ${v.length}, expected ${opts.len}`);
    if (opts.min !== undefined && v.length < opts.min) e.push(`${p}: length ${v.length} < ${opts.min}`);
    if (opts.max !== undefined && v.length > opts.max) e.push(`${p}: length ${v.length} > ${opts.max}`);
    for (let i = 0; i < v.length && e.length < 50; i++) item.check(v[i], `${p}[${i}]`, e);
  });

export const tup = <const T extends readonly Schema<unknown>[]>(...items: T): Schema<{ -readonly [K in keyof T]: Infer<T[K]> }> =>
  mk('tuple', (v, p, e) => {
    if (!Array.isArray(v) || v.length !== items.length) return void e.push(`${p}: expected tuple of ${items.length}`);
    for (let i = 0; i < items.length; i++) items[i].check(v[i], `${p}[${i}]`, e);
  });

export const opt = <T>(inner: Schema<T>): OptionalSchema<T> => ({
  kind: 'optional',
  optional: true,
  check: (v, p, e) => {
    if (v !== undefined) inner.check(v, p, e);
  },
});

export const nullable = <T>(inner: Schema<T>): Schema<T | null> =>
  mk('nullable', (v, p, e) => {
    if (v !== null) inner.check(v, p, e);
  });

export const obj = <S extends Shape>(shape: S): Schema<ObjectOf<S>> =>
  mk('object', (v, p, e) => {
    if (typeof v !== 'object' || v === null || Array.isArray(v) || ArrayBuffer.isView(v)) return void e.push(`${p}: expected object`);
    const o = v as Record<string, unknown>;
    for (const k of Object.keys(shape)) {
      const s = shape[k] as Schema<unknown> & { optional?: boolean };
      if (o[k] === undefined && !s.optional) e.push(`${p}.${k}: missing`);
      else s.check(o[k], `${p}.${k}`, e);
    }
    for (const k of Object.keys(o)) if (!(k in shape)) e.push(`${p}.${k}: unknown key`);
  });

export const rec = <T>(value: Schema<T>): Schema<Record<string, T>> =>
  mk('record', (v, p, e) => {
    if (typeof v !== 'object' || v === null || Array.isArray(v)) return void e.push(`${p}: expected record`);
    for (const k of Object.keys(v as object)) value.check((v as Record<string, unknown>)[k], `${p}.${k}`, e);
  });

export const union = <const T extends readonly Schema<unknown>[]>(...alts: T): Schema<Infer<T[number]>> =>
  mk('union', (v, p, e) => {
    for (const a of alts) {
      const sub: string[] = [];
      a.check(v, p, sub);
      if (sub.length === 0) return;
    }
    e.push(`${p}: matches no alternative`);
  });

type TypedCtor = Float64ArrayConstructor | Float32ArrayConstructor | Uint32ArrayConstructor | Int32ArrayConstructor | Uint16ArrayConstructor | Uint8ArrayConstructor;
export const typed = <C extends TypedCtor>(ctor: C, opts: { multipleOf?: number } = {}): Schema<InstanceType<C>> =>
  mk(ctor.name, (v, p, e) => {
    if (!(v instanceof ctor)) return void e.push(`${p}: expected ${ctor.name}`);
    if (opts.multipleOf && (v as { length: number }).length % opts.multipleOf !== 0) e.push(`${p}: length not a multiple of ${opts.multipleOf}`);
  });

export const refine = <T>(inner: Schema<T>, rule: (v: T) => string | null): Schema<T> =>
  mk(inner.kind, (v, p, e) => {
    const before = e.length;
    inner.check(v, p, e);
    if (e.length === before) {
      const msg = rule(v as T);
      if (msg) e.push(`${p}: ${msg}`);
    }
  });

/** All problems with `value` under `schema` (empty array = valid). */
export function validate<T>(schema: Schema<T>, value: unknown, label = '$'): string[] {
  const errs: string[] = [];
  schema.check(value, label, errs);
  return errs;
}

/** Throw with every problem listed if `value` is not valid. */
export function assertValid<T>(schema: Schema<T>, value: unknown, label = '$'): asserts value is T {
  const errs = validate(schema, value, label);
  if (errs.length) throw new Error(`contract violation (${errs.length}):\n  ` + errs.slice(0, 20).join('\n  '));
}
