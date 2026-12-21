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

    // Océan profond : landMask, landFactor, inlandMask, swamp et carving valent exactement 0 ici.
    // On ne garde que continentalness + moisture (humidité de surface du fond) et on saute le reste.
    if (c.continentalness < OCEAN_EARLY_OUT) {
        float moistRaw = perlin(climatePos / uMoistureScale) * 0.70
                       + perlin(climatePos / (uMoistureScale * 0.48) + vec2(31.4, 17.2)) * 0.30;
        c.moisture = clamp(moistRaw * 1.18 + 0.5, 0.0, 1.0);
        c.temp = 0.0; c.tectonic = 0.0; c.beachAllow = 0.0; c.swamp = 0.0;
        c.desert = 0.0; c.plains = 0.0; c.forest = 0.0; c.jungle = 0.0;
        c.plateauMask = 0.0; c.alpineMask = 0.0;
        return c;
    }

    // Domain warp organique multi-échelles dédié aux frontières climatiques / végétales
    // (casse les isolignes rectilignes du Perlin 4.5 km).
    vec2 vegWarp = vec2(
        perlin(climatePos / 900.0 + vec2(12.4, 51.8)) * 0.68
        + perlin(climatePos / 260.0 + vec2(43.1, 7.9)) * 0.32,
        perlin(climatePos / 900.0 + vec2(67.2, 23.5)) * 0.68
        + perlin(climatePos / 260.0 + vec2(19.8, 84.3)) * 0.32
    ) * 620.0;
    vec2 vegPos = climatePos + vegWarp;

    // Bassin désertique super-macro : déserts rares mais très vastes (5-10+ km),
    // entourés naturellement d'une ceinture de plaines sèches / steppe.
    float desertScale = max(uMoistureScale * 4.2, 18500.0);
    float desertRaw   = perlin(vegPos / desertScale + vec2(43.7, 19.3)) * 0.80
                      + perlin(vegPos / (desertScale * 0.46) + vec2(88.1, 12.6)) * 0.20;
    float desertZone  = clamp(desertRaw * 1.25 + 0.5, 0.0, 1.0);
    float desertHeat  = smoothstep(0.52, 0.72, desertZone);

    float vegMoistRaw = perlin(vegPos / uMoistureScale) * 0.70
                      + perlin(vegPos / (uMoistureScale * 0.48) + vec2(31.4, 17.2)) * 0.30;
    c.moisture = clamp(vegMoistRaw * 1.18 + 0.5 - 0.55 * desertHeat, 0.0, 1.0);

    float tempRaw = perlin(vegPos / (uMoistureScale * 2.4) + vec2(71.3, 29.8)) * 0.78
                  + perlin(vegPos / (uMoistureScale * 0.95) + vec2(15.2, 63.4)) * 0.22;
    c.temp = clamp(tempRaw * 1.15 + 0.5 + 0.22 * desertHeat, 0.0, 1.0);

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

    // Répartition climatique des biomes végétaux (déserts rares/vastes + transitions larges)
    float noSwamp    = 1.0 - smoothstep(0.05, 0.35, c.swamp);
    float desertMask = smoothstep(0.60, 0.72, desertZone)
                     * smoothstep(0.30, 0.50, c.temp)
                     * smoothstep(0.60, 0.30, c.moisture)
                     * noSwamp;
    float jungleMask = smoothstep(0.58, 0.80, c.moisture) * smoothstep(0.48, 0.72, c.temp) * (1.0 - desertMask);
    float forestMask = smoothstep(0.38, 0.66, c.moisture) * (1.0 - jungleMask) * (1.0 - desertMask);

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

int pickDominantBiome(ClimateData c, vec2 worldPos, float h, float slope, float riverSDF) {
    if (h < uOceanLevel) return B_OCEAN;

    // Bruit d'écotone organique multi-échelles (longueur d'onde >= 18-22 m : aucun bruit haute fréquence)
    float ecoNoise = perlin(worldPos / 180.0 + vec2(11.3, 47.2)) * 0.48
                   + perlin(worldPos / 62.0  + vec2(73.9, 19.6)) * 0.34
                   + perlin(worldPos / 22.0  + vec2(31.4, 83.1)) * 0.18;
    float ecoAlt   = perlin(worldPos / 145.0 + vec2(91.7, 28.4)) * 0.55
                   + perlin(worldPos / 48.0  + vec2(14.2, 66.8)) * 0.30
                   + perlin(worldPos / 18.0  + vec2(52.1, 39.5)) * 0.15;

    // Tester les marais avant la plage lorsque swampLevel est proche du niveau de la mer
    if (c.swamp > 0.42 + ecoNoise * 0.12 && h < uSwampLevel + 2.5) return B_SWAMP;

    // Plage strictement côtière (jamais à l'intérieur du continent)
    if (h < uOceanLevel + uBeachMaxHeight + ecoNoise * 3.0 && c.continentalness < 0.42 && c.beachAllow > 0.45 && slope < 0.25) {
        return B_BEACH;
    }

    if (h > uHighMountainHeight + ecoNoise * 160.0 ||
        (h > uHighMountainHeight * 0.65 + ecoAlt * 120.0 && slope > 0.22 + ecoNoise * 0.05)) {
        return B_HIGHMOUNTAIN;
    }

    // Corridor ripisylve / oasis le long des rivières traversant des zones sèches
    float oasis   = 1.0 - smoothstep(4.0, 38.0, riverSDF);
    float wPlains = c.plains + 0.35 * oasis + ecoNoise * 0.42 * smoothstep(0.02, 0.24, c.plains);
    float wDesert = c.desert * (1.0 - 0.65 * oasis) + ecoAlt * 0.44 * smoothstep(0.02, 0.24, c.desert);
    float wForest = c.forest + 0.16 * oasis - ecoNoise * 0.44 * smoothstep(0.02, 0.24, c.forest);
    float wJungle = c.jungle + ecoAlt * 0.40 * smoothstep(0.02, 0.24, c.jungle);

    int   bestId = B_PLAINS;
    float bestW  = wPlains;
    if (wDesert > bestW && h < uHighMountainHeight * 0.65 + ecoAlt * 90.0) { bestW = wDesert; bestId = B_DESERT; }
    if (wForest > bestW) { bestW = wForest; bestId = B_FOREST; }
    if (wJungle > bestW && h < uHighMountainHeight * 0.50 + ecoNoise * 80.0) { bestW = wJungle; bestId = B_JUNGLE; }

    return bestId;
}

float evalSurfaceWetness(ClimateData c, float riverSDF, float slope) {
    float bankWetness  = 1.0 - smoothstep(0.0, max(uBankWidth * 1.2, 1.0), riverSDF);
    float swampWetness = smoothstep(0.35, 0.65, c.swamp);
    float baseWetness  = c.moisture * 0.15 * (1.0 - smoothstep(0.15, 0.45, slope)) * (1.0 - max(c.plateauMask, c.alpineMask));
    return clamp(max(baseWetness, max(bankWetness * 0.85, swampWetness * 0.80)), 0.0, 1.0);
}

#endif  // ENV_WORLD_CLIMATE_GLSL
