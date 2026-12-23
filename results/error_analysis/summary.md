# Error analysis: `finetuned_rerank` (val, test)

232 errors in total, 120 in `errors_sample.csv` for the manual categories.

## scifact

127 errors out of 461 claims.

| Category | Errors | Share |
|---|---|---|
| retrieval_miss | 4 | 3.1% |
| too_cautious | 32 | 25.2% |
| wrong_polarity | 32 | 25.2% |
| overclaim | 59 | 46.5% |

| Flag | In errors | In correct predictions |
|---|---|---|
| negation | 11.0% | 10.5% |
| number | 34.6% | 40.7% |
| long_claim | 3.1% | 0.9% |
| multi_doc_gold | 1.6% | 4.2% |
| low_confidence | 8.7% | 4.2% |

| Claim length (words) | Claims | Accuracy |
|---|---|---|
| <10 | 139 | 0.691 |
| 10-19 | 274 | 0.741 |
| 20-29 | 47 | 0.723 |
| 30+ | 1 | 1.000 |

Calibration (ECE = 0.195):

| Confidence | Claims | Mean confidence | Accuracy |
|---|---|---|---|
| 0.4-0.6 | 25 | 0.534 | 0.560 |
| 0.6-0.8 | 38 | 0.693 | 0.553 |
| 0.8-1.0 | 398 | 0.961 | 0.751 |

Most confident errors per category:

- **retrieval_miss** `scifact-314` gold SUPPORTS, predicted NOT_ENOUGH_INFO (0.99): "Deamination of cytidine to uridine on the minus strand of viral DNA results in catastrophic G-to-A mutations in the viral genome."
- **retrieval_miss** `scifact-431` gold SUPPORTS, predicted NOT_ENOUGH_INFO (0.84): "FoxO3a activation in neuronal death is mediated by reactive oxygen species (ROS)."
- **retrieval_miss** `scifact-1221` gold REFUTES, predicted NOT_ENOUGH_INFO (0.82): "The genomic aberrations found in matasteses are very similar to those found in the primary tumor."
- **too_cautious** `scifact-169` gold REFUTES, predicted NOT_ENOUGH_INFO (0.99): "Bariatric surgery reduces postmenopausal breast cancer."
- **too_cautious** `scifact-847` gold REFUTES, predicted NOT_ENOUGH_INFO (0.99): "New drugs for tuberculosis often do not penetrate the necrotic portion of a tuberculosis lesion in high concentrations."
- **too_cautious** `scifact-835` gold REFUTES, predicted NOT_ENOUGH_INFO (0.99): "NR5A2 does not play a role in development of endometrial tissues."
- **wrong_polarity** `scifact-746` gold SUPPORTS, predicted REFUTES (1.00): "MafA phosphorylation enhances its ubiquitination." / evidence: "We further demonstrate that P/CAF protects MafA from ubiquitination and degradation, suggesting that, upon the release of the coactivator complex, MafA becomes polyubiquitinated and degraded to allow "
- **wrong_polarity** `scifact-742` gold SUPPORTS, predicted REFUTES (1.00): "Macrolides have no protective effect against myocardial infarction." / evidence: "Abciximab administration reduced G' by 63% (P=0.0001) and SAG by 65% (P=0.0007), and no effect was seen in the placebo group."
- **wrong_polarity** `scifact-274` gold REFUTES, predicted SUPPORTS (1.00): "Combination nicotine replacement therapies with varenicline or bupropion lead to significantly higher long-term abstinence rates at 52 weeks than varenicline monotherapy." / evidence: "At 52 weeks, 30.9% of the combination therapy group achieved prolonged and 36.6% achieved 7-day point-prevalence smoking abstinence compared with 24.5% and 29.2% in varenicline monotherapy (OR, 1.39; "
- **overclaim** `scifact-354` gold NOT_ENOUGH_INFO, predicted REFUTES (1.00): "Downregulation and mislocalization of Scribble prevents cell transformation and mammary tumorigenesis." / evidence: "Here, we demonstrate that depletion of Scribble in mammary epithelia disrupts cell polarity, blocks three-dimensional morphogenesis, inhibits apoptosis, and induces dysplasia in vivo that progress to "
- **overclaim** `scifact-688` gold NOT_ENOUGH_INFO, predicted REFUTES (1.00): "Lamins have no effect on nuclear membrane structure maintenance." / evidence: "Taken together, our results suggest a mechanistic role of the nuclear lamina in the organization of chromosome territories, maintenance of genome integrity and proper gene splicing."
- **overclaim** `scifact-1100` gold NOT_ENOUGH_INFO, predicted REFUTES (1.00): "Statins increase blood cholesterol." / evidence: "Indeed, recent studies indicate that some of the cholesterol-independent or "pleiotropic" effects of statins involve improving endothelial function, enhancing the stability of atherosclerotic plaques,"

## climate_fever

105 errors out of 277 claims.

| Category | Errors | Share |
|---|---|---|
| retrieval_miss | 27 | 25.7% |
| too_cautious | 21 | 20.0% |
| wrong_polarity | 11 | 10.5% |
| overclaim | 46 | 43.8% |

| Flag | In errors | In correct predictions |
|---|---|---|
| negation | 15.2% | 21.5% |
| number | 56.2% | 41.3% |
| long_claim | 26.7% | 24.4% |
| multi_doc_gold | 26.7% | 54.7% |
| low_confidence | 21.0% | 14.5% |

| Claim length (words) | Claims | Accuracy |
|---|---|---|
| <10 | 33 | 0.606 |
| 10-19 | 107 | 0.654 |
| 20-29 | 96 | 0.604 |
| 30+ | 41 | 0.585 |

Calibration (ECE = 0.288):

| Confidence | Claims | Mean confidence | Accuracy |
|---|---|---|---|
| 0.0-0.2 | 9 | 0.167 | 0.667 |
| 0.2-0.4 | 18 | 0.293 | 0.500 |
| 0.4-0.6 | 20 | 0.477 | 0.500 |
| 0.6-0.8 | 17 | 0.719 | 0.588 |
| 0.8-1.0 | 213 | 0.966 | 0.643 |

Most confident errors per category:

- **retrieval_miss** `climate_fever-3104` gold SUPPORTS, predicted REFUTES (1.00): "the satellite sensors show less warming in the lower troposphere (approximately 10,000 feet above the earth’s surface) than is reported by surface temperature readings." / evidence: "Urban heat island. In fact, the lower-tropospheric temperatures warm at a slightly greater rate over North America (about 0.28°C/decade using satellite data) than do the surface temperatures (0.27°C/d"
- **retrieval_miss** `climate_fever-28` gold SUPPORTS, predicted REFUTES (0.99): "Volcanoes Melting West Antarctic Glaciers, Not Global Warming" / evidence: "Post-glacial rebound. Recent global warming has caused mountain glaciers and the ice sheets in Greenland and Antarctica to melt and global sea level to rise."
- **retrieval_miss** `climate_fever-976` gold SUPPORTS, predicted NOT_ENOUGH_INFO (0.99): "The gas builds up in the soil, forming mounds called ‘pingoes.’"
- **too_cautious** `climate_fever-1034` gold SUPPORTS, predicted NOT_ENOUGH_INFO (0.90): "Your odds of correctly guessing the outcome of a flipped coin are 1 in 2, but your odds of guessing correctly twice in a row are only 1 in 4 —"
- **too_cautious** `climate_fever-2886` gold SUPPORTS, predicted NOT_ENOUGH_INFO (0.87): "As it happens, the writer of that October 2009 e-mail—Kevin Trenberth, a lead author of the warmist bible, the 2007 Intergovernmental Panel on Climate Change (IPCC) report—told Congress two years ago that evidence for manmade warming is "unequivocal."
- **too_cautious** `climate_fever-2603` gold SUPPORTS, predicted NOT_ENOUGH_INFO (0.82): "While methane is a more potent greenhouse gas than CO2, there is over 200 times more CO2 in the atmosphere."
- **wrong_polarity** `climate_fever-2967` gold SUPPORTS, predicted REFUTES (1.00): "The contribution of waste heat to the global climate is 0.028 W/m2." / evidence: "Waste heat. In cities this source typically contributes 15–50 W/m2 to the local heat balance, and several hundred W/m2 in the center of large cities in cold climates and industrial areas.""
- **wrong_polarity** `climate_fever-2119` gold SUPPORTS, predicted REFUTES (0.99): "Lindzen and Choi find low climate sensitivity" / evidence: "Climate sensitivity. For constant humidity they computed a climate sensitivity of 2.3 °C per doubling of CO2 (which they rounded to 2, the value most often quoted from their work, in the abstract of t"
- **wrong_polarity** `climate_fever-2106` gold REFUTES, predicted SUPPORTS (0.98): "Scientists tried to 'hide the decline' in global temperature" / evidence: "Climatic Research Unit email controversy. Many commentators quoted one email in which Phil Jones said that he had used "Mike's Nature trick" in a 1999 graph for the World Meteorological Organization ""
- **overclaim** `climate_fever-2489` gold NOT_ENOUGH_INFO, predicted REFUTES (1.00): ""Three Australasian researchers have shown that natural forces are the dominant influence on climate, in a study just published in the highly-regarded Journal of Geophysical Research." / evidence: "Global warming. The Intergovernmental Panel on Climate Change (IPCC) Fifth Assessment Report concluded, "It is extremely likely that human influence has been the dominant cause of the observed warming"
- **overclaim** `climate_fever-1449` gold NOT_ENOUGH_INFO, predicted REFUTES (1.00): "43% of CO2 from commercial aviation was linked to passenger movement in narrowbody aircraft, followed by widebody jets (33%), and regional aircraft (5%)." / evidence: "Environmental impact of aviation. In 2018, global commercial operations emitted 918 million tonnes (Mt) of CO₂, 2.4% of all CO₂ emissions: 747 Mt for passenger transport and 171 Mt for freight operati"
- **overclaim** `climate_fever-305` gold NOT_ENOUGH_INFO, predicted REFUTES (1.00): "There is no statistical evidence that global warming is intensifying[…] floods" / evidence: "Climate change in the United States. A report released in March 2012 by the Intergovernmental Panel on Climate Change (IPCC) confirmed that a strong body of evidence links global warming to an increas"

## Climate-FEVER DISPUTED claims

154 claims, model `finetuned`, predictions: {'REFUTES': 39, 'SUPPORTS': 71, 'NOT_ENOUGH_INFO': 44}, mean confidence 0.888.
