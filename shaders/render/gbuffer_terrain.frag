#version 460 core
//  shaders/render/gbuffer_terrain.frag                                 [DEV 2]
//  Matériau de terrain procédural (sans textures) -> G-Buffer.
//    * Albédo de sol par biome, fondu bilinéaire entre texels (l'id se lit avec texelFetch).
//    * Roche selon la pente (N.y), lits de rivière / marais boueux et mouillés.
//    * Pluie : sol mouillé (terrain_material.glsl), flaques et impacts de gouttes (terrain_wetness.glsl).
//    * Neige selon l'altitude et la pente (terrain_material.glsl, paramètres dans UBO_MaterialParams).
//    * Sorties (contrat gbuffer.*) : 0 albédo sRGB + AO, 1 normale monde, 2 matériau, 3 vitesse NDC.
#include "common/global_ubo.glsl"
#include "render/terrain_material.glsl"
#include "render/terrain_wetness.glsl"

in VS_OUT {
    vec3 worldPos;
    vec2 uv;
    vec4 clipCurr;
    vec4 clipPrev;
} fsIn;

layout(binding = TEX_HeightNormal)    uniform sampler2D uHeightNormal;
layout(binding = TEX_BiomeHydro)      uniform sampler2D uBiomeHydro;
layout(binding = TEX_CloudWeatherMap) uniform sampler2D uCloudWeatherMap;

uniform vec3 uChunkOffset;  // coin du chunk relatif à l'origine de rendu (m), partagé avec le vertex shader

layout(location = 0) out vec4 oAlbedo;    // SRGB8_ALPHA8 : rgb albédo (linéaire, encodé par GL_FRAMEBUFFER_SRGB), a AO
layout(location = 1) out vec4 oNormal;    // RGBA16F : xyz normale monde
layout(location = 2) out vec4 oMaterial;  // RGBA8 : r rugosité, g métal, b humidité de surface, a id matériau / 255
layout(location = 3) out vec2 oVelocity;  // RG16F : déplacement NDC (courant - précédent)

void main() {
    // Empreinte d'un pixel au sol (m), calculée avant tout branchement (dérivées).
    float footprint = length(fwidth(fsIn.worldPos.xz));

    // Masque de portail (biome < 0) : perce la paroi intacte de la montagne à l'entrée des tunnels 3D.
    ivec2 bSize  = textureSize(uBiomeHydro, 0);
    ivec2 bTexel = clamp(ivec2(fsIn.uv * vec2(bSize)), ivec2(0), bSize - 1);
    if (texelFetch(uBiomeHydro, bTexel, 0).r < -0.5) discard;

    float localWet, localRain;
    EvaluateLocalWetness(uCloudWeatherMap, fsIn.worldPos.xz, localWet, localRain);

    vec4 hn = textureLod(uHeightNormal, fsIn.uv, 0.0);
    vec3 N  = normalize(hn.gba);  // par pixel : plus net qu'interpolé
    // Matériau partagé avec la voxélisation VXGI (render/terrain_material.glsl).
    TerrainMaterial m = EvaluateTerrainMaterial(uBiomeHydro, fsIn.uv, N, fsIn.worldPos.y, localWet);

    // Flaques + impacts de pluie (sans effet, et sans coût, par temps sec).
    WetSurface ws = WetSurface(N, m.roughness, m.wetness, m.albedo);
    if (localWet > 0.35) {
        ivec2 chunk = ivec2(round(uChunkOffset.xz / CHUNK_SIZE_METERS)) + uEnv.originChunk.xy;
        ws = ApplyPuddlesAndRipples(ws, uHeightNormal, chunk, fsIn.uv, hn.r, m.biome, m.waterSdf, m.snow,
                                    footprint, localWet, localRain);
    }

    vec2 ndcCurr = fsIn.clipCurr.xy / fsIn.clipCurr.w;
    vec2 ndcPrev = fsIn.clipPrev.xy / fsIn.clipPrev.w;

    oAlbedo   = vec4(ws.albedo, 1.0);
    oNormal   = vec4(ws.N, 0.0);
    oMaterial = vec4(ws.roughness, 0.0, ws.wetness, float(m.biome) / 255.0);
    oVelocity = ndcCurr - ndcPrev;
}
