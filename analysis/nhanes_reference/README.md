# NHANES reference sources

Figure S2 uses saved survey summaries. These historical source files document the survey analysis and are excluded from the standard rerun. The survey models were not re-executed for this release.

The substitution block in nhanes_substitutions.py uses the survey definitions in nhanes_axes_pipeline.py, which loads food classification sections of nhanes_crp_pipeline.py. The window script is an additional historical reference. The original code runs selected source sections as Python, so use only reviewed source files. The substitution block retains the original calculation and resolves the adjacent scripts by relative path.

Inputs include the public 2005–2016 NHANES transport files, USDA food and nutrient coding workbooks under nhanes/, and prior/levels_diet_axis_projection.csv and prior/levels_reference_diet_axes.csv. The latter two legacy references are unavailable in this package. The historical scripts also use Excel readers and working paths outside the standard pipeline. Use an isolated working directory. Keep all raw survey inputs and working files outside the published tree.

The substitution models select outcome-specific survey domains. The fasting sample applies to ApoB, LDL-C, triglycerides, insulin and fasting glucose. HDL-C and HbA1c use examination and recall eligibility, and hsCRP has its own availability criteria. The reference distribution uses the ApoB domain.
