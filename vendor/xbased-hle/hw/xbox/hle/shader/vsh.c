/*
 * xbased HLE GPU — NV2A vertex program -> GLSL (pure). See vsh.h.
 *
 * Semantics follow NV_vertex_program1_1 plus the NV2A rules games rely on:
 * - a MAC and an ILU operation in one slot read their operands before
 *   either writes (both results are computed into temporaries first);
 * - MUL/MAD: a zero factor gives zero even against inf/NaN;
 * - RCP(0) = +inf, RCC clamps the magnitude to [2^-64, 2^64];
 * - R12 is oPos;
 * - the program leaves oPos in screen space (the XDK appends the viewport
 *   transform through c[-38]/c[-37]): the epilogue maps x/y back to NDC
 *   with the same mapping as pre-transformed vertices, divides z by the
 *   depth maximum and multiplies by w to undo the perspective divide.
 */
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include "hw/xbox/hle/shader/ff.h"
#include "hw/xbox/hle/shader/vsh.h"
#include "subprojects/nv2a_vsh_cpu/src/nv2a_vsh_disassembler.h"

typedef struct Buf {
    char *p;
    size_t cap, len;
    bool overflow;
} Buf;

static void put(Buf *b, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(b->p + b->len, b->len < b->cap ? b->cap - b->len : 0, fmt, ap);
    va_end(ap);
    if (n < 0 || b->len + (size_t)n >= b->cap) {
        b->overflow = true;
        b->len = b->cap;
        return;
    }
    b->len += (size_t)n;
}

/* NV2A output register file: 0 oPos, 3 oD0, 4 oD1, 5 oFog, 6 oPts, 7 oB0,
 * 8 oB1, 9..12 oT0..oT3 (1, 2 unused). */
static const char *k_out[16] = {
    "oPos", "oUnused1", "oUnused2", "oD0", "oD1", "oFog", "oPts", "oB0", "oB1",
    "oT0", "oT1", "oT2", "oT3", "oUnused13", "oUnused14", "oUnused15",
};

static const char k_sw[4] = { 'x', 'y', 'z', 'w' };

static void mask_str(Nv2aVshWritemask m, char *s)
{
    unsigned v = (unsigned)m, n = 0;
    if (v & 8) s[n++] = 'x';
    if (v & 4) s[n++] = 'y';
    if (v & 2) s[n++] = 'z';
    if (v & 1) s[n++] = 'w';
    s[n] = 0;
}

static void in_str(Buf *b, const Nv2aVshInput *in)
{
    char reg[48];
    switch (in->type) {
    case NV2ART_TEMPORARY:
        snprintf(reg, sizeof(reg), in->index == 12 ? "oPos" : "R%u", in->index);
        break;
    case NV2ART_INPUT:
        snprintf(reg, sizeof(reg), "v%u", in->index & 15);
        break;
    case NV2ART_CONTEXT:
        if (in->is_relative) {
            snprintf(reg, sizeof(reg), "c[clamp(A0 + %u, 0, 191)]", in->index);
        } else {
            snprintf(reg, sizeof(reg), "c[%u]", in->index % 192);
        }
        break;
    default:
        snprintf(reg, sizeof(reg), "vec4(0.0)");
        break;
    }
    put(b, "%s%s.%c%c%c%c", in->is_negated ? "-" : "", reg, k_sw[in->swizzle[0] & 3],
        k_sw[in->swizzle[1] & 3], k_sw[in->swizzle[2] & 3], k_sw[in->swizzle[3] & 3]);
}

/* Result expression of one operation (vec4), operands already swizzled. */
static void op_expr(Buf *b, const Nv2aVshOperation *o)
{
#define I(n) in_str(b, &o->inputs[n])
    switch (o->opcode) {
    case NV2AOP_MOV: I(0); break;
    case NV2AOP_MUL: put(b, "mulz("); I(0); put(b, ", "); I(1); put(b, ")"); break;
    case NV2AOP_ADD: put(b, "("); I(0); put(b, " + "); I(1); put(b, ")"); break;
    case NV2AOP_MAD:
        put(b, "(mulz("); I(0); put(b, ", "); I(1); put(b, ") + "); I(2); put(b, ")");
        break;
    case NV2AOP_DP3: put(b, "vec4(dot(("); I(0); put(b, ").xyz, ("); I(1); put(b, ").xyz))");
        break;
    case NV2AOP_DP4: put(b, "vec4(dot("); I(0); put(b, ", "); I(1); put(b, "))"); break;
    case NV2AOP_DPH:
        put(b, "vec4(dot(("); I(0); put(b, ").xyz, ("); I(1); put(b, ").xyz) + ("); I(1);
        put(b, ").w)");
        break;
    case NV2AOP_DST:
        put(b, "dst4("); I(0); put(b, ", "); I(1); put(b, ")");
        break;
    case NV2AOP_MIN: put(b, "min("); I(0); put(b, ", "); I(1); put(b, ")"); break;
    case NV2AOP_MAX: put(b, "max("); I(0); put(b, ", "); I(1); put(b, ")"); break;
    case NV2AOP_SLT: put(b, "vec4(lessThan("); I(0); put(b, ", "); I(1); put(b, "))"); break;
    case NV2AOP_SGE:
        put(b, "vec4(greaterThanEqual("); I(0); put(b, ", "); I(1); put(b, "))");
        break;
    case NV2AOP_ARL: I(0); break;
    case NV2AOP_RCP: put(b, "rcp4(("); I(0); put(b, ").x)"); break;
    case NV2AOP_RCC: put(b, "rcc4(("); I(0); put(b, ").x)"); break;
    case NV2AOP_RSQ: put(b, "rsq4(("); I(0); put(b, ").x)"); break;
    case NV2AOP_EXP: put(b, "exp4(("); I(0); put(b, ").x)"); break;
    case NV2AOP_LOG: put(b, "log4(("); I(0); put(b, ").x)"); break;
    case NV2AOP_LIT: put(b, "lit4("); I(0); put(b, ")"); break;
    default:         put(b, "vec4(0.0)"); break;
    }
#undef I
}

/* fogw: set when the program writes oFog */
static void out_write(Buf *b, const Nv2aVshOutput *o, const char *val, bool *fogw)
{
    char m[5];
    mask_str(o->writemask, m);
    switch (o->type) {
    case NV2ART_TEMPORARY:
        if (m[0]) {
            if (o->index == 12) {
                put(b, "    oPos.%s = %s.%s;\n", m, val, m);
            } else {
                put(b, "    R%u.%s = %s.%s;\n", o->index % 12, m, val, m);
            }
        }
        break;
    case NV2ART_OUTPUT:
        if (m[0] && (o->index & 15) == 5) {
            /* oFog: the fog coordinate is x, which takes the most
             * significant masked component (a ".w" write lands in x) */
            *fogw = true;
            put(b, "    oFog.x = %s.%c;\n", val, m[strlen(m) - 1]);
        } else if (m[0]) {
            put(b, "    %s.%s = %s.%s;\n", k_out[o->index & 15], m, val, m);
        }
        break;
    case NV2ART_ADDRESS:
        /* ARL floors, but an index the program computes as a whole number
         * (a bone's, from a byte attribute times 765: i / 255 * 765) can land
         * a rounding error below it here where the NV2A lands on it: floored,
         * the vertex took the bone's previous matrix row, and Azurik's model
         * threw a few of its vertices into the ground. A bias far above fp32's
         * error at these magnitudes, far below an intended fraction's. */
        put(b, "    A0 = int(floor(%s.x + 1.0 / 1024.0));\n", val);
        break;
    default:                            /* CONTEXT writes: state programs only */
        break;
    }
}

static const char k_lib[] =
    "vec4 mulz(vec4 a, vec4 b) {\n"
    "  vec4 r = a * b;\n"
    "  vec4 z = vec4(equal(a, vec4(0.0))) + vec4(equal(b, vec4(0.0)));\n"
    "  return mix(r, vec4(0.0), greaterThan(z, vec4(0.0)));\n"
    "}\n"
    "vec4 dst4(vec4 a, vec4 b) { return vec4(1.0, a.y * b.y, a.z, b.w); }\n"
    "vec4 rcp4(float x) { return vec4(x == 0.0 ? uintBitsToFloat(0x7F800000u) : 1.0 / x); }\n"
    "vec4 rcc4(float x) {\n"
    "  float r = 1.0 / x;\n"
    "  float m = clamp(abs(r), uintBitsToFloat(0x1F800000u), uintBitsToFloat(0x5F800000u));\n"
    "  return vec4((r < 0.0 || (r == 0.0 && floatBitsToUint(r) != 0u)) ? -m : m);\n"
    "}\n"
    "vec4 rsq4(float x) {\n"
    "  float a = abs(x);\n"
    "  return vec4(a == 0.0 ? uintBitsToFloat(0x7F800000u) : inversesqrt(a));\n"
    "}\n"
    "vec4 exp4(float x) {\n"
    "  float f = floor(x);\n"
    "  return vec4(exp2(f), x - f, exp2(x), 1.0);\n"
    "}\n"
    "vec4 log4(float x) {\n"
    "  float a = abs(x);\n"
    "  if (a == 0.0) return vec4(-uintBitsToFloat(0x7F800000u), 1.0,\n"
    "                            -uintBitsToFloat(0x7F800000u), 1.0);\n"
    "  float e = floor(log2(a));\n"
    "  return vec4(e, a / exp2(e), log2(a), 1.0);\n"
    "}\n"
    "vec4 lit4(vec4 s) {\n"
    "  float x = max(s.x, 0.0), y = max(s.y, 0.0);\n"
    "  float w = clamp(s.w, -127.9961, 127.9961);\n"
    "  return vec4(1.0, x, x > 0.0 ? exp2(w * log2(y)) : 0.0, 1.0);\n"
    "}\n";

/* The declarations and main's start: the inputs (v0..v15, current values
 * for registers no array feeds), the outputs, the registers. */
static void head(Buf *bp, const HleVshKey *k)
{
    Buf b = *bp;
    const char *interp = k->flat ? "flat " : "";
    put(&b, "#version 450\n%s", hle_push_glsl());
    put(&b, "layout(set = 1, binding = 0, std140) uniform VshConst { vec4 c[192]; "
            "vec4 vcur[16]; };\n"
            "invariant gl_Position;\n");
    for (unsigned i = 0; i < 16; i++) {
        if (k->in_mask & (1u << i)) {
            put(&b, "layout(location = %u) in %s v%u_in;\n", i,
                (k->cmp_mask >> i) & 1 ? "uvec2" : (k->int_mask >> i) & 1 ? "ivec4" : "vec4", i);
        }
    }
    put(&b, "layout(location = 0) %sout vec4 vDiffuse;\n"
            "layout(location = 1) %sout vec4 vSpecular;\n"
            "layout(location = 2) out vec4 vTex0;\n"
            "layout(location = 3) out vec4 vTex1;\n"
            "layout(location = 4) out vec4 vTex2;\n"
            "layout(location = 5) out vec4 vTex3;\n"
            "layout(location = 6) out float vFog;\n"
            "layout(location = 7) %sout vec4 vBack0;\n"
            "layout(location = 8) %sout vec4 vBack1;\n" HLE_SNAP_OUT_GLSL, interp, interp, interp, interp);
    if (k->wbuf) {      /* W-buffering: perspective-correct w for the depth */
        put(&b, "layout(location = 9) out float vW;\n");
    }
    put(&b, "%s", k_lib);
    put(&b, "void main() {\n  vSnap = vec4(0.0);\n");
    for (unsigned i = 0; i < 16; i++) {
        if (k->in_mask & (1u << i) && (k->cmp_mask >> i) & 1) {
            /* fetched as two 16-bit halves: the dword is often only 2-byte aligned */
            put(&b, "  int v%up = int(v%u_in.x | (v%u_in.y << 16u));\n"
                    "  vec4 v%u = vec4(vec3(bitfieldExtract(v%up, 0, 11), "
                    "bitfieldExtract(v%up, 11, 11), bitfieldExtract(v%up, 22, 10)) / "
                    "vec3(1023.0, 1023.0, 511.0), 1.0);\n", i, i, i, i, i, i, i);
        } else if (k->in_mask & (1u << i) && (k->w1_mask >> i) & 1) {
            /* a three-component array through its four-component format */
            put(&b, "  vec4 v%u = vec4(vec3(v%u_in.xyz), 1.0);\n", i, i);
        } else if (k->in_mask & (1u << i)) {
            put(&b, "  vec4 v%u = vec4(v%u_in);\n", i, i);
        } else {
            /* not in the arrays: the NV2A reads the register's current value
             * (SET_VERTEX_DATA*: Halo's decals take their tint and fade from
             * SetVertexDataColor(9)) */
            put(&b, "  vec4 v%u = vcur[%u];\n", i, i);
        }
    }
    for (unsigned i = 0; i < 16; i++) {
        if (k->in_mask & (1u << i) & (k->in_mask >> 16)) {
            /* a "3W" array's third component is w, z 0 (vsh.h in_mask) */
            put(&b, "  v%u = vec4(v%u.xy, 0.0, v%u.z);\n", i, i, i);
        }
    }
    put(&b, "  int A0 = 0;\n"
            "  vec4 R0 = vec4(0.0), R1 = vec4(0.0), R2 = vec4(0.0), R3 = vec4(0.0);\n"
            "  vec4 R4 = vec4(0.0), R5 = vec4(0.0), R6 = vec4(0.0), R7 = vec4(0.0);\n"
            "  vec4 R8 = vec4(0.0), R9 = vec4(0.0), R10 = vec4(0.0), R11 = vec4(0.0);\n"
            "  vec4 oPos = vec4(0.0, 0.0, 0.0, 1.0), oD0 = vec4(0.0, 0.0, 0.0, 1.0);\n"
            "  vec4 oD1 = vec4(0.0, 0.0, 0.0, 1.0), oFog = vec4(0.0, 0.0, 0.0, 1.0);\n"
            "  vec4 oPts = vec4(0.0, 0.0, 0.0, 1.0), oB0 = vec4(0.0, 0.0, 0.0, 1.0);\n"
            "  vec4 oB1 = vec4(0.0, 0.0, 0.0, 1.0), oT0 = vec4(0.0, 0.0, 0.0, 1.0);\n"
            "  vec4 oT1 = vec4(0.0, 0.0, 0.0, 1.0), oT2 = vec4(0.0, 0.0, 0.0, 1.0);\n"
            "  vec4 oT3 = vec4(0.0, 0.0, 0.0, 1.0);\n"
            "  vec4 oUnused1, oUnused2, oUnused13, oUnused14, oUnused15;\n");
    *bp = b;
}

static void tail(Buf *b, const HleVshKey *k, bool fogw, bool carry);

/* the operands an operation reads, as op_expr turns them into GLSL */
static unsigned op_inputs(const Nv2aVshOperation *o)
{
    switch (o->opcode) {
    case NV2AOP_MOV: case NV2AOP_ARL: case NV2AOP_RCP: case NV2AOP_RCC: case NV2AOP_RSQ:
    case NV2AOP_EXP: case NV2AOP_LOG: case NV2AOP_LIT:
        return 1;
    case NV2AOP_MUL: case NV2AOP_ADD: case NV2AOP_DP3: case NV2AOP_DP4: case NV2AOP_DPH:
    case NV2AOP_DST: case NV2AOP_MIN: case NV2AOP_MAX: case NV2AOP_SLT: case NV2AOP_SGE:
        return 2;
    case NV2AOP_MAD:
        return 3;
    default:
        return 0;
    }
}

static void use_op(const Nv2aVshOperation *o, HleVshUse *u, bool *any)
{
    for (unsigned n = op_inputs(o), i = 0; i < n; i++) {
        const Nv2aVshInput *in = &o->inputs[i];
        if (in->type == NV2ART_CONTEXT) {
            if (in->is_relative) {
                u->rel = true;
                continue;
            }
            const uint8_t ix = (uint8_t)(in->index % 192);  /* as in_str names it */
            if (!*any) {
                u->lo = u->hi = ix;
                *any = true;
            } else {
                u->lo = ix < u->lo ? ix : u->lo;
                u->hi = ix > u->hi ? ix : u->hi;
            }
        } else if (in->type == NV2ART_INPUT) {
            u->inputs |= (uint16_t)(1u << (in->index & 15));
        }
    }
}

static bool identity_swz(const Nv2aVshInput *in)
{
    return in->swizzle[0] == NV2ASW_X && in->swizzle[1] == NV2ASW_Y && in->swizzle[2] == NV2ASW_Z &&
           in->swizzle[3] == NV2ASW_W && !in->is_negated && !in->is_relative;
}

/* What a register component holds, as far as the position's w goes: the
 * DP4 of v0 with constant dp4 (-1 none), else what it depends on
 * (HLE_VSH_WDEP_*: 0 the constants alone). */
typedef struct WKind {
    uint8_t dep;
    int16_t dp4;
} WKind;

static const WKind k_wmore = { HLE_VSH_WDEP_MORE, -1 };

/* component c (x..w, the swizzle's pick) of input in; as an operand
 * (keep_dp4 false) a DP4's value counts as the vertex data it reads */
static WKind wk_in(const Nv2aVshInput *in, unsigned c, const WKind (*t)[4], bool keep_dp4)
{
    const unsigned s = in->swizzle[c] & 3;
    switch (in->type) {
    case NV2ART_CONTEXT:
        return (WKind){ 0, -1 };
    case NV2ART_INPUT:
        return (WKind){ in->index == 0 && s == NV2ASW_W ? HLE_VSH_WDEP_V0W : HLE_VSH_WDEP_MORE, -1 };
    case NV2ART_TEMPORARY:
        if (in->index <= 12) {
            const WKind k = t[in->index][s];
            return k.dp4 >= 0 && !keep_dp4 ? (WKind){ HLE_VSH_WDEP_V0W | HLE_VSH_WDEP_MORE, -1 } : k;
        }
        return k_wmore;
    default:
        return k_wmore;
    }
}

static void wk_or(WKind *r, WKind k)
{
    r->dep |= k.dep;
}

/* What operation o leaves in component c of what it writes */
static WKind wk_op(const Nv2aVshOperation *o, unsigned c, const WKind (*t)[4])
{
    const Nv2aVshInput *a = &o->inputs[0], *b = &o->inputs[1];
    WKind r = { 0, -1 };
    switch (o->opcode) {
    case NV2AOP_MOV:
        return wk_in(a, c, t, true);
    case NV2AOP_DP4: {
        const Nv2aVshInput *p = a->type == NV2ART_CONTEXT ? b : a, *q = a->type == NV2ART_CONTEXT ? a : b;
        if (p->type == NV2ART_INPUT && p->index == 0 && identity_swz(p) && q->type == NV2ART_CONTEXT &&
            identity_swz(q)) {
            return (WKind){ 0, (int16_t)(q->index % 192) };
        }
        for (unsigned i = 0; i < 4; i++) {
            wk_or(&r, wk_in(a, i, t, false));
            wk_or(&r, wk_in(b, i, t, false));
        }
        return r;
    }
    case NV2AOP_DP3: case NV2AOP_DPH:
        for (unsigned i = 0; i < 3; i++) {
            wk_or(&r, wk_in(a, i, t, false));
            wk_or(&r, wk_in(b, i, t, false));
        }
        if (o->opcode == NV2AOP_DPH) {
            wk_or(&r, wk_in(b, 3, t, false));
        }
        return r;
    case NV2AOP_MUL: case NV2AOP_ADD: case NV2AOP_MIN: case NV2AOP_MAX: case NV2AOP_SLT: case NV2AOP_SGE:
        wk_or(&r, wk_in(a, c, t, false));
        wk_or(&r, wk_in(b, c, t, false));
        return r;
    case NV2AOP_MAD:
        wk_or(&r, wk_in(a, c, t, false));
        wk_or(&r, wk_in(b, c, t, false));
        wk_or(&r, wk_in(&o->inputs[2], c, t, false));
        return r;
    case NV2AOP_RCP: case NV2AOP_RCC: case NV2AOP_RSQ: case NV2AOP_EXP: case NV2AOP_LOG:
        return (WKind){ wk_in(a, 0, t, false).dep, -1 };   /* a scalar: the operand's first pick */
    default:
        return k_wmore;
    }
}

static void wk_write(const Nv2aVshOperation *o, const WKind *v, WKind (*t)[4])
{
    for (unsigned i = 0; i < 2; i++) {
        const Nv2aVshOutput *out = &o->outputs[i];
        unsigned r;
        if (out->type == NV2ART_TEMPORARY && out->index <= 12) {
            r = out->index;
        } else if (out->type == NV2ART_OUTPUT && (out->index & 15) == 0) {
            r = 12;                         /* oPos, which R12 reads back */
        } else {
            continue;
        }
        for (unsigned c = 0; c < 4; c++) {
            if (out->writemask & (8u >> c)) {   /* x 8, y 4, z 2, w 1 */
                t[r][c] = v[c];
            }
        }
    }
}

/* What a register component holds, as far as the depth goes: a product with
 * c[58].z (0 when the viewport's z scale is), that plus c[59].z (then
 * c[59].z itself), or anything else */
enum { ZK_OTHER, ZK_Z58, ZK_C59 };

static uint8_t zk_in(const Nv2aVshInput *in, unsigned c, const uint8_t (*t)[4])
{
    const unsigned s = in->swizzle[c] & 3;
    if (in->type == NV2ART_CONTEXT && !in->is_relative && s == 2) {
        return in->index == 58 ? ZK_Z58 : in->index == 59 && !in->is_negated ? ZK_C59 : ZK_OTHER;
    }
    if (in->type == NV2ART_TEMPORARY && in->index <= 12 && !in->is_negated) {
        return t[in->index][s];
    }
    if (in->type == NV2ART_TEMPORARY && in->index <= 12) {
        return t[in->index][s] == ZK_Z58 ? ZK_Z58 : ZK_OTHER;     /* (-0 is 0) */
    }
    return ZK_OTHER;
}

static uint8_t zk_op(const Nv2aVshOperation *o, unsigned c, const uint8_t (*t)[4])
{
    const uint8_t a = zk_in(&o->inputs[0], c, t), b = zk_in(&o->inputs[1], c, t);
    switch (o->opcode) {
    case NV2AOP_MOV:
        return a;
    case NV2AOP_MUL:
        return a == ZK_Z58 || b == ZK_Z58 ? ZK_Z58 : ZK_OTHER;
    case NV2AOP_MAD: {
        const uint8_t k = zk_in(&o->inputs[2], c, t);
        return a == ZK_Z58 || b == ZK_Z58 ? (k == ZK_C59 || k == ZK_Z58 ? k : ZK_OTHER) : ZK_OTHER;
    }
    case NV2AOP_ADD:
        return a == ZK_Z58 ? (b == ZK_C59 || b == ZK_Z58 ? b : ZK_OTHER) :
               b == ZK_Z58 && a == ZK_C59 ? ZK_C59 : ZK_OTHER;
    default:
        return ZK_OTHER;
    }
}

static void zk_write(const Nv2aVshOperation *o, const uint8_t *v, uint8_t (*t)[4])
{
    for (unsigned i = 0; i < 2; i++) {
        const Nv2aVshOutput *out = &o->outputs[i];
        unsigned r;
        if (out->type == NV2ART_TEMPORARY && out->index <= 12) {
            r = out->index;
        } else if (out->type == NV2ART_OUTPUT && (out->index & 15) == 0) {
            r = 12;
        } else {
            continue;
        }
        for (unsigned c = 0; c < 4; c++) {
            if (out->writemask & (8u >> c)) {
                t[r][c] = v[c];
            }
        }
    }
}

bool hle_vsh_uses(const uint32_t *tokens, unsigned nslots, HleVshUse *u)
{
    bool any = false;
    u->lo = 1;      /* no constant named: an empty range */
    u->hi = 0;
    u->rel = false;
    u->inputs = 0;
    u->wpos = -1;
    u->wdep = HLE_VSH_WDEP_MORE;
    u->zvp = false;
    WKind t[13][4];
    uint8_t zt[13][4];
    for (unsigned i = 0; i < 13; i++) {
        for (unsigned c = 0; c < 4; c++) {
            t[i][c] = (WKind){ 0, -1 };     /* registers start at 0, oPos at (0, 0, 0, 1) */
            zt[i][c] = ZK_OTHER;
        }
    }
    for (unsigned s = 0; s < nslots && s < HLE_VSH_MAX_SLOTS; s++) {
        Nv2aVshStep st;
        memset(&st, 0, sizeof(st));
        if (nv2a_vsh_parse_step(&st, tokens + 4 * s) != NV2AVPR_SUCCESS) {
            return false;
        }
        /* both operations read before either writes */
        WKind wm[4], wi[4];
        uint8_t zm[4], zi[4];
        for (unsigned c = 0; c < 4; c++) {
            wm[c] = st.mac.opcode != NV2AOP_NOP ? wk_op(&st.mac, c, (const WKind (*)[4])t) : k_wmore;
            wi[c] = st.ilu.opcode != NV2AOP_NOP ? wk_op(&st.ilu, c, (const WKind (*)[4])t) : k_wmore;
            zm[c] = st.mac.opcode != NV2AOP_NOP ? zk_op(&st.mac, c, (const uint8_t (*)[4])zt) : ZK_OTHER;
            zi[c] = ZK_OTHER;               /* (the ILU's results: no viewport depth) */
        }
        if (st.mac.opcode != NV2AOP_NOP) {
            use_op(&st.mac, u, &any);
            wk_write(&st.mac, wm, t);
            zk_write(&st.mac, zm, zt);
        }
        if (st.ilu.opcode != NV2AOP_NOP) {
            use_op(&st.ilu, u, &any);
            wk_write(&st.ilu, wi, t);
            zk_write(&st.ilu, zi, zt);
        }
        if (st.is_final) {
            break;
        }
    }
    u->wpos = t[12][3].dp4;     /* R12 is oPos */
    u->wdep = t[12][3].dp4 >= 0 ? 0 : t[12][3].dep;
    u->zvp = zt[12][2] == ZK_C59;
    return true;
}

size_t hle_vsh_glsl(const uint32_t *tokens, unsigned nslots, const HleVshKey *k,
                    char *buf, size_t cap)
{
    Buf b = { buf, cap, 0, false };
    head(&b, k);
    bool final = false, fogw = false;
    for (unsigned s = 0; s < nslots && s < HLE_VSH_MAX_SLOTS && !final; s++) {
        Nv2aVshStep st;
        memset(&st, 0, sizeof(st));
        if (nv2a_vsh_parse_step(&st, tokens + 4 * s) != NV2AVPR_SUCCESS) {
            return 0;
        }
        final = st.is_final;
        bool mac = st.mac.opcode != NV2AOP_NOP, ilu = st.ilu.opcode != NV2AOP_NOP;
        if (!mac && !ilu) {
            continue;
        }
        put(&b, "  { /* slot %u */\n", s);
        if (mac) {
            put(&b, "    vec4 m = ");
            op_expr(&b, &st.mac);
            put(&b, ";\n");
        }
        if (ilu) {
            put(&b, "    vec4 i = ");
            op_expr(&b, &st.ilu);
            put(&b, ";\n");
        }
        for (unsigned o = 0; mac && o < 2; o++) {
            out_write(&b, &st.mac.outputs[o], "m", &fogw);
        }
        for (unsigned o = 0; ilu && o < 2; o++) {
            out_write(&b, &st.ilu.outputs[o], "i", &fogw);
        }
        put(&b, "  }\n");
    }
    if (!final) {
        return 0;
    }
    tail(&b, k, fogw, true);
    return b.overflow ? 0 : b.len;
}

size_t hle_vsh_glsl_wrap(const HleVshKey *k, const char *body, bool fogw, char *buf, size_t cap)
{
    Buf b = { buf, cap, 0, false };
    head(&b, k);
    put(&b, "%s", body);
    tail(&b, k, fogw, false);
    return b.overflow ? 0 : b.len;
}

#if defined(XBEMU_HOST)
/* xbemu: at distance 0 D3D's vertex fog is all fog. FIFA Soccer 2005 draws
 * its menus' backgrounds, panels and badges with it, through programs
 * writing no oFog: only the text, whose program writes it, was not black. */
bool hle_vsh_fog_table(bool enable, uint32_t mode, float start, float end)
{
    const bool vertex = (mode & 3) == 3 && start == 1.0f && end == 0.0f;
    return enable && (mode & 3) != 0 && !vertex;
}
#endif

/* main's end: the outputs from the registers, oPos (screen space) to clip
 * space. fogw: oFog was written; carry: a title's program (not the fixed
 * function's, ffhw.c, whose push block's mvp is its matrix), which takes the
 * fog left for it when it writes none. */
static void tail(Buf *bp, const HleVshKey *k, bool fogw, bool carry)
{
    Buf b = *bp;
    /* specular off (NV2A SPECULAR_ENABLE clear): the pixel stage sees
     * (0, 0, 0, 1) whatever the program wrote */
    const char *d1 = k->spec_off ? "vec4(0.0, 0.0, 0.0, 1.0)" : "clamp(oD1, 0.0, 1.0)";
    const char *b1 = k->spec_off ? "vec4(0.0, 0.0, 0.0, 1.0)" : "clamp(oB1, 0.0, 1.0)";
    put(&b, "  vDiffuse = clamp(oD0, 0.0, 1.0);\n"
            "  vSpecular = %s;\n"
            "  vBack0 = clamp(oB0, 0.0, 1.0);\n"
            "  vBack1 = %s;\n"
            "  vTex0 = oT0; vTex1 = oT1; vTex2 = oT2; vTex3 = oT3;\n", d1, b1);
    /* A program that leaves oFog alone takes the fog the vertex 6 before it
     * left (the NV2A's last 6 vertices, pb/pbdraw.c g_fogc): the draw's
     * vertex i's at i mod 6 in the push block's mvp (vk/draw.c), or, nothing
     * left, unfogged: Halo draws its Bink movies with fog enabled through a
     * program writing no oFog, and they show on the console (factor 1 under
     * FOGTABLEMODE NONE, vertex fog, distance 0 under the table modes). */
    if (fogw) {
        put(&b, "  vFog = oFog.x;\n");
    } else if (carry) {
        put(&b, "  { int m = gl_VertexIndex %% 6; vFog = pc.mvp[m >> 2][m & 3]; }\n");
    } else {
        put(&b, "  vFog = %s;\n", k->fog_table ? "0.0" : "1.0");
    }
    put(&b, "  gl_PointSize = max(oPts.x, 1.0) * float(max((pc.flags >> 16) & 255u, 1u));\n"
            /* screen space -> clip space (the NV2A rasterizer's subpixel
             * placement, ff.h) */
            "  float w = oPos.w;\n"
            "  if (w == 0.0) w = 1.0;\n"
            /* the NV2A keeps w finite (magnitude at most 2^64): D3D's XYZRHW
             * pass-through takes RCP of rhw, and rhw 0 (Otogi's title art)
             * would make w +inf and drop the primitive */
            "  if (isinf(w)) w = w > 0.0 ? uintBitsToFloat(0x5F800000u) : uintBitsToFloat(0xDF800000u);\n"
            "  vec2 scr = oPos.xy;\n"
            HLE_SUBPIXEL_GLSL("scr")
            HLE_TEXEL_EDGE_GLSL("scr")
            "  vec2 ndc = scr * pc.vp + vec2(-1.0, 1.0);\n");
    /* The NV2A clips on the depth it tests: under W-buffering that is w (the
     * pixel stage's), and without a depth test nothing. The program's z then
     * must not clip the primitive (Forza's sky dome past the far plane, its
     * minimap at z far below 0), so the clip z only keeps w >= 0. */
    if (!k->wbuf && !k->zfree) {
        put(&b, HLE_ZNORM_GLSL("oPos.z", "zN"));
    }
    put(&b, "  gl_Position = vec4(ndc * w, %s, w);\n", k->wbuf || k->zfree ? "0.0" : "zN * w");
    if (k->zclamp && g_hle_glsl_zclamp) {
        put(&b, HLE_ZCLAMP_GLSL);
    }
    if (g_hle_glsl_zw) {
        put(&b, HLE_ZW_NUDGE_GLSL);
    }
    put(&b, "%s}\n", k->wbuf ? "  vW = w;\n" : "");
    *bp = b;
}
