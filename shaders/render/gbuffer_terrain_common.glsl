//  shaders/render/gbuffer_terrain_common.glsl                          [DEV 2]
//  Corps partagé du shader de terrain PBR : compilé en deux variantes :
//    * gbuffer_terrain.frag        (early_fragment_tests, sans discard -> plein Early-Z)
//    * gbuffer_terrain_portal.frag (avec ENV_TERRAIN_CAVE_PORTAL -> découpe des portails)
#include "common/global_ubo.glsl"
#include "render/terrain_pbr.glsl"
#include "render/terrain_wetness.glsl"

in VS_OUT {
    vec3 worldPos;
    vec2 uv;
    vec4 clipCurr;
    vec4 clipPrev;
} fsIn;

layout(binding = TEX_HeightNormal)         uniform sampler2D      uHeightNormal;
layout(binding = TEX_BiomeHydro)           uniform sampler2D      uBiomeHydro;
layout(binding = TEX_CloudWeatherMap)      uniform sampler2D      uCloudWeatherMap;
layout(binding = TEX_TerrainMaterialArray) uniform sampler2DArray uTerrainMaterialArray;

uniform vec3  uChunkOffset;            // coin du chunk relatif à l'origine de rendu (m)
uniform bool  uUseTerrainTextures;     // true quand les textures 2K sont chargées et activées
uniform float uTerrainTileScale;       // taille d'une répétition de texture au sol (m)
uniform float uTerrainNormalStrength;  // intensité du normal mapping
uniform float uTerrainHeightBlend;     // douceur du height-blending

layout(location = 0) out vec4 oAlbedo;    // SRGB8_ALPHA8 : rgb albédo linéaire, a AO
layout(location = 1) out vec4 oNormal;    // RGBA16F : xyz normale monde
layout(location = 2) out vec4 oMaterial;  // RGBA8 : r rugosité, g métal, b humidité, a id matériau / 255
layout(location = 3) out vec2 oVelocity;  // RG16F : déplacement NDC (courant - précédent)

void main() {
    // Empreinte et dérivées spatiales calculées en flux uniforme AVANT tout discard / branchement.
    float footprint  = length(fwidth(fsIn.worldPos.xz));
    vec3  dPosX      = dFdx(fsIn.worldPos);
    vec3  dPosY      = dFdy(fsIn.worldPos);
    float distMeters = length(fsIn.worldPos - envCameraPosition());

#ifdef ENV_TERRAIN_CAVE_PORTAL
    // Masque de portail (biome < 0) : iso-contour bilinéaire pour lisser l'embouchure des tunnels 3D.
    ivec2 bSize      = textureSize(uBiomeHydro, 0);
    vec4  gB         = textureGather(uBiomeHydro, fsIn.uv, 0);
    vec2  fB         = fract(fsIn.uv * vec2(bSize) - 0.5);
    float m00        = (gB.w < -0.5) ? 1.0 : 0.0;
    float m10        = (gB.z < -0.5) ? 1.0 : 0.0;
    float m01        = (gB.x < -0.5) ? 1.0 : 0.0;
    float m11        = (gB.y < -0.5) ? 1.0 : 0.0;
    float portalMask = mix(mix(m00, m10, fB.x), mix(m01, m11, fB.x), fB.y);
    if (portalMask > 0.55) discard;
#endif

    float localWet, localRain;
    EvaluateLocalWetness(uCloudWeatherMap, fsIn.worldPos.xz, localWet, localRain);

    vec4 hn = textureLod(uHeightNormal, fsIn.uv, 0.0);
    vec3 N  = normalize(hn.gba);

    TerrainMaterial m;
    vec3  detailN = N;
    float ao      = 1.0;
    if (uUseTerrainTextures) {
        m = EvaluateTerrainPbr(uTerrainMaterialArray, uHeightNormal, uBiomeHydro,
                               fsIn.uv, N, fsIn.worldPos, dPosX, dPosY, localWet, distMeters,
                               uTerrainTileScale, uTerrainNormalStrength, uTerrainHeightBlend,
                               detailN, ao);
    } else {
        m = EvaluateTerrainMaterial(uBiomeHydro, fsIn.uv, N, fsIn.worldPos.y, localWet);
    }

    // Flaques + impacts de pluie (sans effet, et sans coût, par temps sec).
    WetSurface ws = WetSurface(detailN, m.roughness, m.wetness, m.albedo);
    if (localWet > 0.35) {
        ivec2 chunk = ivec2(round(uChunkOffset.xz / CHUNK_SIZE_METERS)) + uEnv.originChunk.xy;
        ws = ApplyPuddlesAndRipples(ws, uHeightNormal, chunk, fsIn.uv, hn.r, m.biome, m.waterSdf, m.snow,
                                    footprint, localWet, localRain);
    }

    vec2 ndcCurr = fsIn.clipCurr.xy / fsIn.clipCurr.w;
    vec2 ndcPrev = fsIn.clipPrev.xy / fsIn.clipPrev.w;

    oAlbedo   = vec4(ws.albedo, ao);
    oNormal   = vec4(normalize(ws.N), 0.0);
    oMaterial = vec4(ws.roughness, 0.0, ws.wetness, float(m.biome) / 255.0);
    oVelocity = ndcCurr - ndcPrev;
}
