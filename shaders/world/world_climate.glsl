// shaders/world/world_climate.glsl                                     [DEV 1]
// Cohérence climatique macro, masques de massifs (plateaux / alpes) et attribution des biomes.
#ifndef ENV_WORLD_CLIMATE_GLSL
#define ENV_WORLD_CLIMATE_GLSL

// Seuil sous lequel le terrain est forcément océanique (smoothstep côtier : bord bas >= 0.2575)
const float OCEAN_EARLY_OUT = 0.25;

// Domaine par plaques Voronoi (arXiv:2610.00301v1) : chaque plaque définit un continent/île
// borné par des mers, garantissant des réseaux fluviaux locaux, déterministes et 100 % autonomes.
// Retourne (distance au bord de plaque en m, distance au centre de la plaque en m).
vec2 evalPlateMetrics(vec2 pos, float plateSize) {
    vec2  p  = pos / plateSize;
    vec2  ip = floor(p);
    float d1 = 1e9;
    float d2 = 1e9;
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dx = -1; dx <= 1; ++dx) {
            vec2 cell = ip + vec2(float(dx), float(dz));
            vec2 jit  = hash22(cell + vec2(37.1, 91.7)) * 0.34;
            vec2 seed = cell + 0.5 + jit;
            float d   = length(p - seed);
            if (d < d1) {
                d2 = d1;
                d1 = d;
            } else if (d < d2) {
                d2 = d;
            }
        }
    }
    return vec2(0.5 * (d2 - d1) * plateSize, d1 * plateSize);
}

ClimateData evalClimate(vec2 worldPos) {
    ClimateData c;

    // Grands continents par plaques Voronoi (~20 km pour continentScale = 4000 m, >= 18 km).
    // Le domain warp (0.045) reste strictement sous la marge océanique (~0.08) au bord de plaque :
    // les rivières restent locales à leur continent tout en offrant d'immenses plaines/forêts/déserts.
    float plateSize = max(uContinentScale * 5.0, 18000.0);
    vec2  warpQ     = worldPos / (plateSize * 0.28);
    vec2  climatePos = worldPos + vec2(
        perlin(warpQ + vec2(17.1, 3.7)),
        perlin(warpQ + vec2(9.4, 23.2))
    ) * (plateSize * 0.045);

    vec2  plateM      = evalPlateMetrics(climatePos, plateSize);
    float edgeNorm    = plateM.x / plateSize; // 0 au bord de plaque (océan), ~0.35..0.50 au cœur
    float coastDetail = perlin(climatePos / (uContinentScale * 0.55) + vec2(13.7, 4.1)) * 0.028;

    // Enveloppe continentale : bande océanique au bord de plaque, puis 1.0 sur tout le vaste intérieur
    float plateLandMask = smoothstep(0.025, 0.13, edgeNorm + coastDetail);

    // À l'intérieur du continent, on retrouve la variation naturelle Perlin [0.34..0.95] (basses terres,
    // plaines, forêts, déserts, marais côtiers, plateaux et chaînes de montagnes) sans jamais retomber à 0.
    float contRaw   = perlin(climatePos / uContinentScale) * 0.72
                    + perlin(climatePos / (uContinentScale * 0.42) + vec2(13.7, 4.1)) * 0.28;
    float innerCont = clamp(contRaw * 1.10 + 0.52, 0.34, 0.96);
    c.continentalness = mix(0.08, innerCont, plateLandMask);

    float moistRaw = perlin(climatePos / uMoistureScale) * 0.70
                   + perlin(climatePos / (uMoistureScale * 0.48) + vec2(31.4, 17.2)) * 0.30;
    c.moisture = clamp(moistRaw * 1.18 + 0.5, 0.0, 1.0);

    // Océan profond : landMask, landFactor, inlandMask, swamp et carving valent exactement 0 ici.
    // On ne garde que continentalness + moisture (humidité de surface du fond) et on saute le reste.
    if (c.continentalness < OCEAN_EARLY_OUT) {
        c.temp = 0.0; c.tectonic = 0.0; c.beachAllow = 0.0; c.swamp = 0.0;
        c.desert = 0.0; c.plains = 0.0; c.forest = 0.0; c.jungle = 0.0;
        c.plateauMask = 0.0; c.alpineMask = 0.0;
        return c;
    }

    float tempRaw = perlin(climatePos / (uMoistureScale * 1.3) + vec2(71.3, 29.8));
    c.temp = clamp(tempRaw * 1.15 + 0.5, 0.0, 1.0);

    float coastStyle = clamp(perlin(worldPos / (uContinentScale * 0.25) + vec2(4.2, 8.9)) * 1.4 + 0.5, 0.0, 1.0);
    c.beachAllow = smoothstep(0.35, 0.65, coastStyle);

    // Axe tectonique + ceinture orogénique C1 pour des chaînes continues et des massifs de plateaux
    float tectRaw = perlin(climatePos / (uContinentScale * 0.50) + vec2(53.1, 12.4)) * 0.75
                  + perlin(climatePos / (uContinentScale * 0.24) + vec2(19.3, 81.2)) * 0.25;
    c.tectonic = clamp(tectRaw * 1.35 + 0.5, 0.0, 1.0);

    float beltN    = perlin(climatePos / (uContinentScale * 0.62) + vec2(7.3, 41.9));
    float beltMask = smoothstep(0.68, 0.98, 1.0 - clamp(beltN * beltN * 3.0, 0.0, 1.0));

    float inlandMask = smoothstep(0.35, 0.65, c.continentalness);
    c.plateauMask    = inlandMask * smoothstep(0.42, 0.14, c.tectonic) * (1.0 - 0.65 * beltMask);
    float alpineBlob = smoothstep(0.58, 0.92, c.tectonic);
    c.alpineMask     = inlandMask * max(alpineBlob, beltMask * 0.75);

    // Bassins de marais : uniquement sur vraies plaines côtières basses (jamais sur plateaux hauts ni falaises)
    float nearCoast = 1.0 - smoothstep(0.12, 0.34, edgeNorm);
    float aboveSea  = smoothstep(0.30, 0.36, c.continentalness);
    float flatCoast = 1.0 - smoothstep(0.38, 0.52, innerCont);
    float lowReg    = clamp(perlin(climatePos / (uContinentScale * 0.42) + vec2(11.4, 27.8)) * 1.25 + 0.5, 0.0, 1.0);
    float lowRelief = 1.0 - smoothstep(0.35, 0.58, lowReg);
    float noMtn     = 1.0 - smoothstep(0.0, 0.18, max(c.plateauMask, c.alpineMask));
    c.swamp         = nearCoast * aboveSea * flatCoast * lowRelief * noMtn * smoothstep(0.50, 0.76, c.moisture);

    // Répartition climatique des biomes végétaux
    float desertMask = smoothstep(0.42, 0.24, c.moisture) * smoothstep(0.42, 0.62, c.temp);
    float jungleMask = smoothstep(0.62, 0.78, c.moisture) * smoothstep(0.52, 0.72, c.temp);
    float forestMask = smoothstep(0.44, 0.62, c.moisture) * (1.0 - jungleMask);

    c.desert = desertMask;
    c.jungle = jungleMask;
    c.forest = forestMask;
    c.plains = max(0.0, 1.0 - desertMask - jungleMask - forestMask);

    float invVeg = 1.0 / max(c.desert + c.jungle + c.forest + c.plains, 1e-4);
    c.desert *= invVeg;
    c.jungle *= invVeg;
    c.forest *= invVeg;
    c.plains *= invVeg;

    return c;
}

int pickDominantBiome(ClimateData c, float h, float slope) {
    if (h < uOceanLevel) return B_OCEAN;

    // Tester les marais avant la plage lorsque swampLevel est proche du niveau de la mer
    if (c.swamp > 0.42 && h < uSwampLevel + 2.5) return B_SWAMP;

    // Plage strictement côtière (jamais à l'intérieur du continent)
    if (h < uOceanLevel + uBeachMaxHeight && c.continentalness < 0.42 && c.beachAllow > 0.45 && slope < 0.25) {
        return B_BEACH;
    }

    if (h > uHighMountainHeight || (h > uHighMountainHeight * 0.65 && slope > 0.22)) {
        return B_HIGHMOUNTAIN;
    }

    int   bestId = B_PLAINS;
    float bestW  = c.plains;
    if (c.desert > bestW && h < uHighMountainHeight * 0.65) { bestW = c.desert; bestId = B_DESERT; }
    if (c.forest > bestW) { bestW = c.forest; bestId = B_FOREST; }
    if (c.jungle > bestW && h < uHighMountainHeight * 0.50) { bestW = c.jungle; bestId = B_JUNGLE; }

    return bestId;
}

float evalSurfaceWetness(ClimateData c, float riverSDF, float slope) {
    float bankWetness  = 1.0 - smoothstep(0.0, max(uBankWidth * 1.2, 1.0), riverSDF);
    float swampWetness = smoothstep(0.35, 0.65, c.swamp);
    float baseWetness  = c.moisture * 0.15 * (1.0 - smoothstep(0.15, 0.45, slope)) * (1.0 - max(c.plateauMask, c.alpineMask));
    return clamp(max(baseWetness, max(bankWetness * 0.85, swampWetness * 0.80)), 0.0, 1.0);
}

#endif  // ENV_WORLD_CLIMATE_GLSL
