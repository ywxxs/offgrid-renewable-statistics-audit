# Conceptual ladder and indicator identifiability

## 1. Ladder definitions

| Layer | Measurement construct | Current implementation |
|---|---|---|
| L1 | Nameplate capacity | end-of-year renewable installed capacity, MW |
| L2 | Irradiation-normalised energy index | nameplate × CF / global mean CF |
| L3 | Actual generation | GWh |
| L4 | Available electricity | generation × (1 − line losses) |
| L5 | Affordability proxy | energy spending under an assumed tariff / GDP |
| L6 | Modern energy service proxy | electrification rate |

L2 is an average energy-output index, not reliable capacity. L5 uses an assumed tariff and is a proxy. L6's electrification rate cannot separate on-grid from off-grid.

## 2. Units and physical constraints

```text
1 MW = 1,000,000 W
1 GWh = 1,000 MWh
CF = generation_gwh × 1000 / (capacity_mw × hours)
```

In the 2022 conceptual ladder of 220 countries, 1 country reports generation above the nameplate physical ceiling. The test uses an end-of-year capacity approximation; future runs should use annual-average capacity.

## 3. Technology capacity factors

2019–2022 global generation-to-capacity ratios: Bioenergy 0.496, Geothermal 0.758, Hydropower 0.402, Solar PV 0.134, Wind 0.257, CSP 0.238, Marine 0.219. The PV-GIS physically derived Solar PV CF is 0.136, close to the statistical value, but the two do not constitute independent validation.

## 4. Nameplate versus energy-index rankings

The energy index illustrates the effect of irradiance differences on average energy output:

- Ecuador: nameplate #65 → energy index #78 (−13);
- Papua New Guinea: nameplate #50 → energy index #62 (−12);
- Costa Rica: nameplate #82 → energy index #93 (−11);
- Chad and Algeria rise 8 and 6 places respectively.

These ranking changes are not reliable-capacity rankings. Reliable capacity requires hourly resource–load matching, storage and ELCC/capacity-credit methods.

## 5. Descriptive association of installations with electrification

In the unsaturated-country sample (`access < 95%`), per-capita renewable installations show regionally heterogeneous associations with the electrification rate:

| Region | Association slope | p-value | n |
|---|---:|---:|---:|
| Africa | +5.51 | 0.00413 | 47 |
| Americas | +12.61 | 0.399 | 5 |
| Asia | −1.26 | 0.345 | 8 |
| Oceania | +4.42 | 0.895 | 6 |

This is a cross-sectional OLS association, not a causal marginal contribution. It must not be written as "each additional unit of capacity delivers X electrification".

## 6. Identifiability boundaries

- Total-renewable and off-grid-renewable installations are separately identifiable, but off-grid is a sub-indicator and the two must not be added;
- gross cumulative installations and functioning installations are not fully identifiable with current data; cohort survival models and external lifetime data are needed;
- the average energy index is computable, but reliable capacity is not identifiable from an annual-average CF alone;
- the electrification rate is observable but cannot by itself identify the off-grid system contribution;
- cross-sectional associations are estimable, but policy causality is not identifiable;
- the off-grid dedicated extract and the generic total-renewable extract do not have fully consistent scopes; when off-grid capacity / total renewable capacity > 1, keep the raw value, set `offgrid_share` to missing and flag `scope_mismatch`, never silently truncate to 100%.
