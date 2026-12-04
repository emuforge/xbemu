/*
 * xbased HLE GPU — NV2A vertex program (XDK xvs microcode) -> GLSL 4.50
 * (spec §5.8; pure). Decoding uses subprojects/nv2a_vsh_cpu; the GLSL is
 * HLE's own (independent of the LLE render path).
 *
 * Interface (shared with vk/draw.c and the pixel generators):
 * - inputs: layout(location = N) in vN_in for each bit of in_mask (vec4;
 *   ivec4 for int_mask: S32K shorts; uvec2 for cmp_mask: the two 16-bit
 *   halves of a packed 11:11:10 dword, unpacked here); unbound registers
 *   read their current values vcur[N] (SetVertexData*);
 * - constants: set 1, binding 0, std140 { vec4 c[192]; vec4 vcur[16]; };
 * - push constants: HleFfPush (vp = screen -> NDC mapping, zscale);
 * - outputs: location 0 oD0, 1 oD1, 2..5 oT0..oT3, 6 fog (x), 7 oB0, 8 oB1.
 */
#ifndef HW_XBOX_HLE_SHADER_VSH_H
#define HW_XBOX_HLE_SHADER_VSH_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define HLE_VSH_MAX_SLOTS 136
#define HLE_VSH_CONSTANTS 192
#define HLE_VSH_CUR_REGS  16    /* current attribute values after the constants */

typedef struct HleVshKey {
    uint32_t in_mask;           /* vertex attribute registers bound (bit per vN); bits
                                   16-31: of those, "3W" arrays (size 7, D3D's
                                   FLOAT2H): their three components x, y and w, z 0
                                   (the XDK's d3d8types.h; read as x, y, z they put
                                   a projective q in r, and w was 1) */
    uint16_t int_mask;          /* of those, fetched as signed integers */
    uint16_t cmp_mask;          /* of those, packed 11:11:10 dwords */
    uint8_t flat;               /* SHADEMODE FLAT */
    uint8_t spec_off;           /* specular off: oD1 / oB1 read as (0, 0, 0, 1) */
    uint8_t wbuf;               /* W-buffering: oPos.w to the pixel stage (vW) */
    uint8_t zfree;              /* no depth test: the program's z clips nothing */
    uint8_t fog_table;          /* FOGTABLEMODE other than NONE (a program writing
                                   no oFog: distance 0, else factor 1) */
    uint8_t zclamp;             /* depth clamped, not clipped (the pipeline's: in the
                                   padding, the key's size is the pipeline record's) */
    uint16_t w1_mask;           /* of in_mask, three-component arrays fetched with
                                   their four-component format (the driver's lacks
                                   vertex support: AMD's for 8 and 16 bits), the
                                   fourth read past them: w is 1 (in the padding too) */
} HleVshKey;

/* What a program reads of the constant block: the constants it names (lo
 * to hi; none when lo > hi), whether it reaches any through A0 (then any of
 * them), and its input registers (bit per vN: one no array feeds reads
 * vcur). The decoder copies only that much into a draw's block. */
typedef struct HleVshUse {
    uint8_t lo, hi;
    bool rel;
    uint16_t inputs;
    int16_t wpos;               /* the constant c[wpos] whose DP4 with v0 is oPos.w (directly or
                                   moved through a register), -1 any other w: with its x, y and
                                   z 0 the positions have no perspective (pb/pbdraw.c flat2d) */
    uint8_t wdep;               /* wpos -1: what else oPos.w depends on, HLE_VSH_WDEP_* bits
                                   (0: constants alone) */
    bool zvp;                   /* oPos.z is a product with c[58].z plus c[59].z (the XDK's
                                   viewport transform): with c[58].z 0 every vertex's depth
                                   is c[59].z (a viewport of MinZ = MaxZ) */
} HleVshUse;
#define HLE_VSH_WDEP_V0W  1u    /* the position's w (D3D's pre-transformed vertices: 1 / rhw) */
#define HLE_VSH_WDEP_MORE 2u    /* any other vertex input, or an operation not followed */

/* u for nslots instructions up to the FINAL one; false when a slot does not
 * decode (then take it all). */
bool hle_vsh_uses(const uint32_t *tokens, unsigned nslots, HleVshUse *u);

/* Parses nslots 4-dword instructions (stopping at the FINAL one) and writes
 * the GLSL into buf. Returns the length, or 0 when a slot does not decode,
 * no instruction is FINAL, or the text does not fit. */
size_t hle_vsh_glsl(const uint32_t *tokens, unsigned nslots, const HleVshKey *k,
                    char *buf, size_t cap);
/* The same shader around body, GLSL statements in main that set the
 * registers (v0..v15 read, R0..R11 scratch; oPos in screen space as a
 * program leaves it, oD0, oD1, oB0, oB1, oT0..oT3, oFog, oPts); fogw: body
 * writes oFog. Returns the length, 0 when it does not fit. */
size_t hle_vsh_glsl_wrap(const HleVshKey *k, const char *body, bool fogw, char *buf, size_t cap);

#if defined(XBEMU_HOST)
/* xbemu: HleVshKey.fog_table of a fog mode (FOGTABLEMODE) and its start and
 * end. Push-buffer mode decodes D3D's vertex fog as linear with p0 1 and
 * p1 1, which is start 1 and end 0: the factor is the coordinate. So it is
 * not a table mode, and a program writing no oFog has factor 1. */
bool hle_vsh_fog_table(bool enable, uint32_t mode, float start, float end);
#endif

#endif
