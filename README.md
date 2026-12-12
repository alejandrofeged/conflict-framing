<p align="center"><img src="assets/banner.svg" alt="Conflict Framing Elasticity: a three-layer diagnostic of media coverage and democratic erosion in 40 countries, 2017 to 2026" width="100%"></p>

<p align="center">
  <img src="https://img.shields.io/badge/status-manuscript-000000?style=flat-square" alt="status: manuscript">
  <img src="https://img.shields.io/badge/data-GDELT%20via%20BigQuery-000000?style=flat-square" alt="data: GDELT via BigQuery">
  <img src="https://img.shields.io/badge/code-Python%20%C2%B7%20SQL-000000?style=flat-square" alt="code: Python and SQL">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-000000?style=flat-square" alt="license: MIT"></a>
</p>

How sharply does news tone follow the conflict or cooperation content of the events being reported? This repository measures that coupling, the conflict framing elasticity (β), in 40 countries from 872 million events in the GDELT Event Database. After correcting a measurement break inside GDELT itself, β rises worldwide from 2016 to 2026, and the countries where it rises fastest are hybrid regimes and flawed democracies, not authoritarian states.

**[Read the manuscript (PDF)](manuscript.pdf)** · Alejandro Feged-Rivadeneira, Tecnológico de Monterrey · [ORCID 0000-0001-8649-4213](https://orcid.org/0000-0001-8649-4213)

## Highlights

<table>
<tr>
<td align="center" width="25%"><h3>872M</h3><sub>GDELT news events analysed, 1979 to early 2026</sub></td>
<td align="center" width="25%"><h3>40</h3><sub>countries in the 2017 to 2026 panel</sub></td>
<td align="center" width="25%"><h3>−6.47</h3><sub>tone points lost at the GDELT v1 to v2 transition, a measurement artifact</sub></td>
<td align="center" width="25%"><h3>+0.004/yr</h3><sub>rise in global β after 2016 (p = .022)</sub></td>
</tr>
</table>

- **The 2015 tone collapse is an artifact, not a media change.** The largest annual tone decline falls in 2015 for all nine countries and all seventeen CAMEO event types examined, while the Goldstein scale moves by 0.05. All trend analyses therefore start in 2016.
- **β rises inside the consistent window.** Global β goes from 0.25 to 0.31 (slope 0.004 per year, R² = 0.46, p = .022).
- **The fastest risers sit in the contested middle.** Seven countries show a significant rise in β (p < .05): Honduras, Uganda, Malaysia, Tanzania, Bolivia, Turkey and Mexico. Ecuador is marginal (p = .067). All eight are hybrid regimes or flawed democracies in the EIU 2024 classification. Authoritarian regimes are flat or declining; only Djibouti and Burkina Faso decline significantly.
- **β is not a proxy for democracy scores.** Across the 40 countries, static β (Spearman ρ = −0.13, p = .43) and its rate of change (ρ = −0.06, p = .72) are close to uncorrelated with the EIU Democracy Index 2024. Mean tone carries the strongest relation.

<table>
<tr>
<td width="38%" valign="top"><img src="figures/pub_fig1_jump.png" alt="Annual centroid of GDELT tone and Goldstein scores, 1979 to 2026"><br><sub><b>Figure 1.</b> Annual centroid of tone and Goldstein, 1979 to 2026: tone drops 6.47 points across the 2012 to 2015 transition while Goldstein barely moves.</sub></td>
<td width="62%" valign="top"><img src="figures/pub_fig2_slope.png" alt="Global conflict framing elasticity by year, with the United States, Venezuela and Colombia"><br><sub><b>Figure 2.</b> Global β by year, with the United States, Venezuela and Colombia; gray band marks the v1 to v2 transition, dotted line the post-2016 trend (+0.004 per year, p = .022).</sub></td>
</tr>
</table>

## What is here

| Path | Contents |
|---|---|
| [`manuscript.pdf`](manuscript.pdf) | The manuscript. |
| [`queries/`](queries/) | Seven BigQuery SQL extracts from `gdelt-bq.full.events`. `01` global tone by Goldstein binned scatter, 1979 to 2026. `02` annual statistics for nine countries. `03` annual statistics by CAMEO event type. `04` global annual summary. `05` binned scatter for six core countries (Venezuela, Colombia, United States, Brazil, Mexico, United Kingdom). `06` and `07` binned scatter from 2017 for the election countries of Cárdenas-Sánchez et al. (2022), in two batches. |
| [`scripts/`](scripts/) | `01` synchronicity diagnostic and z-score correction. `02` β estimation, floor-effect test and the persistent homology step. `03` placeholder that points to `02`. `04` 1-skeleton in tone by Goldstein space. `05` Δβ trajectories and canary identification. `06` EIU Democracy Index correlations. `07` main and supplementary figures. |
| [`figures/`](figures/) | Figures 1 to 5 (`pub_fig1_jump`, `pub_fig2_slope`, `pub_fig3_zscore`, `fig4_skeleton`, `fig5_dynamics`) and supplementary figures (`pub_figS*`, `figS_*`). |
| [`LICENSE`](LICENSE) | MIT. |

## Reproduce

1. **Get the extracts.** GDELT is public on Google BigQuery (project `gdelt-bq`, table `full.events`; free tier at [console.cloud.google.com](https://console.cloud.google.com)). Run each query in `queries/` and download the result as CSV. Each query is designed to stay within BigQuery's free-tier limits when run on its own. The extracts are not stored in this repository.
2. **Install.** Python 3.9 or later. No versions are pinned.
   ```bash
   pip install pandas numpy scipy matplotlib scikit-learn ripser persim networkx adjustText
   ```
3. **Point the scripts at your files.** The scripts still carry the absolute paths of the environment where they were first run. They read extracts from `/mnt/user-data/uploads/<BigQuery job name>.csv` and write figures to `/home/claude/pub_*.png`. Edit the `pd.read_csv(...)` calls and the output paths (`OUT` in `07_publication_figures.py`, `plt.savefig(...)` elsewhere) before running. The data frames map to the queries as follows:

   | Variable in the scripts | Query |
   |---|---|
   | `global_scatter` | `01_global_scatter.sql` |
   | `country_annual` | `02_country_annual.sql` |
   | `topic_annual` | `03_topic_annual.sql` |
   | `annual_global` | `04_global_annual.sql` |
   | `country_scatter` | `05_country_scatter.sql` |
   | `df_bq1`, `df_bq2` (concatenated) | `06_election_countries_batch1.sql`, `07_election_countries_batch2.sql` |

4. **Run** the scripts in numeric order, `01` to `07` (`03` does nothing on its own). Figures are written to the output path you set in step 3.

## Method in brief

- **Data.** GDELT Event Database (Leetaru and Schrodt 2013) through BigQuery: 872,575,515 events from 1979 to early 2026. Two fields per event: average tone (automated sentiment) and the Goldstein conflict-cooperation scale (−10 to +10). Events are assigned to countries by `ActionGeo_CountryCode` and binned in steps of 0.5 on both axes. The 40 countries are 34 election countries from Table 1 of Cárdenas-Sánchez et al. (2022) plus six that complete the regional and democratic-quality coverage (Venezuela, Colombia, United States, Brazil, Mexico, United Kingdom).
- **Synchronicity diagnostic.** For each country and each CAMEO event type, find the year of the largest annual tone decline. If every unit breaks in the same year, the break is in the measurement, not in the media.
- **Z-score correction.** Country tone as a within-year z-score against the global annual mean and standard deviation. This removes the level shift and keeps cross-country differences.
- **Layer 1, β.** Weighted least-squares slope of tone on Goldstein for each country-year, weighted by event count. Higher β means tone separates conflictual from cooperative events more sharply.
- **Layer 2, position.** Each country placed by mean tone and mean Goldstein (standardized) and joined to its neighbours in a 1-skeleton (Rips graph) at ε = 1.0. Persistent homology (H₀, H₁) compares the pre-2012 and post-2016 regimes.
- **Layer 3, Δβ.** Linear slope of annual β from 2017 to 2026 for each country, reported next to its EIU Democracy Index 2024 class.
- **Tests.** Linear regression for trends, one-way ANOVA across countries, Spearman correlations with the Democracy Index, and Welch's t for the pre/post level shift (confounded by the measurement change, as the manuscript notes).

## Status and limitations

Single-author manuscript in preparation. What the analysis does not show:

- **It does not show that β leads democratic erosion.** The manuscript proposes β as a media-side leading indicator. Whether Δβ actually precedes measurable deterioration (electoral integrity, protest, regime change) is future work and has not been tested.
- **It does not establish why the 2015 break happened.** GDELT 2.0 added machine translation from 65 languages and much wider non-Western source monitoring, and source composition is the likely mechanism. Source-level filtering has not been run.
- **It measures coverage**, not media production or audience reception.

Measurement caveats:

- Tone comes from automated sentiment analysis and may carry cross-language bias.
- The z-score correction assumes relative positions are comparable across the two measurement regimes.
- The level shift in β (pre-2012 mean 0.099, post-2016 mean 0.285) limits trend analysis to about a decade. GDELT data end in early 2026, so 2026 is a partial year.
- Δβ assumes a linear trend. Some trajectories (Ecuador, Honduras) are non-monotonic.
- Country-level Δβ p-values are reported per country, without correction for 40 comparisons.
- Venezuela's low β reflects both uniformly negative framing and a narrower tonal range (statistical compression). The two readings are not mutually exclusive.
- The 40-country sample is not exhaustive. China and many small democracies are absent.
- The scripts are not yet portable (see Reproduce, step 3), and package versions are not pinned.

## Citation

```
Feged-Rivadeneira, A. (2026). The conflict framing elasticity: A three-layer
diagnostic of media coverage and democratic erosion in 40 countries, 2017–2026.
[Manuscript in preparation]. Tecnológico de Monterrey.
```

```bibtex
@unpublished{fegedrivadeneira2026conflict,
  author = {Feged-Rivadeneira, Alejandro},
  title  = {The Conflict Framing Elasticity: A Three-Layer Diagnostic of Media Coverage and Democratic Erosion in 40 Countries, 2017--2026},
  note   = {Manuscript in preparation. Tecnol{\'o}gico de Monterrey},
  year   = {2026}
}
```

Related work: Cárdenas-Sánchez, D., Sampayo, A. M., Rodríguez-Prieto, M., & Feged-Rivadeneira, A. (2022). A comparative framework to analyze convergence on Twitter electoral conversations. *Scientific Reports*, 12, 19062. https://doi.org/10.1038/s41598-022-21861-6. Companion repository on the topology of the same elections: [shape-of-democracy](https://github.com/alejandrofeged/shape-of-democracy).

## License

Code: MIT License. See [LICENSE](LICENSE). GDELT data are public through Google BigQuery. The EIU Democracy Index 2024 is published by the Economist Intelligence Unit under its own terms.

Contact: Alejandro Feged-Rivadeneira, Tecnológico de Monterrey, `alejandrofeged@tec.mx`.

<p><img src="https://raw.githubusercontent.com/alejandrofeged/alejandrofeged/main/assets/remolinos-banda.jpg" alt="" width="100%"></p>
<p align="center">Part of <a href="https://github.com/alejandrofeged">github.com/alejandrofeged</a> · <a href="https://alejandrofeged.netlify.app/">alejandrofeged.netlify.app</a></p>
