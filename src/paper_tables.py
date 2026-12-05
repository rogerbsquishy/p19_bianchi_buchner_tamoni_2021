"""Published numbers from Bianchi, Buchner, and Tamoni (2021) and the
corrigendum (Bianchi, Buchner, Hoogteijling, and Tamoni, 2021), and the
mapping from our model names to the rows of each table.

R2OOS values are in percent for maturities 2, 3, 4, 5, 7, 10 years, followed
by the equal-weighted portfolio across maturities (EW). ``None`` marks a row
that does not appear in that version of the table.

Sources: original paper Tables 1, 2, 5 (Panel A), 6; corrigendum Tables R1,
R2, R3 (Panel A). Transcribed from the published PDFs.
"""

COLS = ["xr2", "xr3", "xr4", "xr5", "xr7", "xr10", "EW"]

# A replicated row "matches" the published row if the mean absolute R2OOS gap
# over the six maturities is at most this many percentage points. Fixed by the
# team; used by test_replication_vs_paper.py and quoted in the report.
REPLICATION_TOLERANCE_PP = 5.0

# model name -> (row label, original Table 1 values, corrigendum Table R1 values)
TABLE1 = {
    "A. PCA and PLS": {
        "PCA10_fwd": ("PCA (10 of 10 components)", [-53.0, -36.2, -27.5, -20.3, -12.4, -0.7, -17.7], [-92.8, -71.0, -59.5, -49.9, -37.4, -20.8, -45.2]),
        "PCA5_fwd": ("PCA (5 of 10 components)", [-54.9, -38.8, -30.4, -20.3, -15.3, -3.1, -20.0], [-78.3, -59.4, -49.1, -36.9, -30.1, -14.7, -36.0]),
        "PCA3_fwd": ("PCA (3 of 10 components)", [-17.6, -10.2, -5.3, 1.0, 2.9, 10.2, 1.0], [-30.7, -22.2, -15.9, -8.1, -5.3, 3.4, -7.8]),
        "PCAsq5_fwd": ("PCA-squared (5 of 10 components)", [-55.0, -42.1, -32.5, -22.6, -16.4, -5.5, -22.4], [-99.3, -83.8, -70.6, -57.1, -47.0, -31.1, -55.7]),
        "PCAsq3_fwd": ("PCA-squared (3 of 10 components)", [-46.8, -38.8, -30.6, -21.0, -17.0, -8.9, -22.5], [-86.8, -77.4, -66.3, -52.9, -47.0, -37.5, -55.5]),
        "PLS5_fwd": ("Partial least squares (5 components)", [-56.3, -40.5, -33.4, -25.7, -18.6, -9.5, -24.8], [-93.4, -73.9, -64.8, -54.1, -43.5, -30.0, -52.0]),
        "PLS3_fwd": ("Partial least squares (3 components)", [-57.9, -40.7, -31.9, -22.9, -14.6, -1.8, -20.2], [-85.2, -65.0, -54.3, -43.4, -32.2, -15.7, -39.3]),
    },
    "B. Penalized linear regressions": {
        "Ridge_fwd": ("Ridge", [-40.1, -25.8, -18.9, -11.4, -6.0, 4.6, -9.9], [-67.0, -49.3, -40.8, -31.4, -24.5, -10.8, -29.5]),
        "Lasso_fwd": ("Lasso", [-11.5, -8.1, -2.5, 0.2, 2.3, 9.3, 2.3], [-22.9, -23.0, -20.0, -19.7, -21.2, -15.6, -19.4]),
        "ElasticNet_fwd": ("Elastic net", [-10.7, -8.4, -5.1, 0.4, 0.3, 7.0, 0.7], [-22.5, -22.5, -24.2, -18.1, -23.3, -18.1, -21.2]),
    },
    "C. Regression trees and neural networks": {
        "GBT_fwd": ("Gradient boosted tree", [4.9, 4.9, 7.0, 10.8, 7.1, 11.2, 8.9], [-64.9, -73.8, -75.1, -64.4, -62.4, -53.2, -64.2]),
        "RF_fwd": ("Random forest", [12.2, 13.1, 15.2, 17.4, 14.9, 16.0, 15.9], [-18.4, -13.7, -11.7, -7.4, -8.2, -5.0, -9.0]),
        "ET_fwd": ("Extreme tree", [3.9, 10.1, 14.3, 16.9, 19.7, 24.6, 17.9], [-26.6, -22.9, -20.6, -17.2, -18.3, -17.0, -20.0]),
        "NN1L3_fwd": ("NN - 1 layer (3 nodes)", [12.7, 16.4, 19.5, 21.6, 23.1, 26.4, 23.0], [2.6, 4.3, 4.5, 4.4, 4.4, 3.8, 4.4]),
        "NN1L5_fwd": ("NN - 1 layer (5 nodes)", [7.0, 10.7, 14.6, 17.2, 18.9, 22.9, 18.2], [2.8, 4.3, 4.9, 4.6, 4.5, 3.8, 4.6]),
        "NN1L7_fwd": ("NN - 1 layer (7 nodes)", [-3.2, 3.0, 7.1, 12.1, 13.6, 17.1, 11.5], [2.8, 4.0, 4.3, 3.9, 3.8, 3.2, 3.9]),
        "NN2L3_fwd": ("NN - 2 layer (3 nodes each)", [7.4, 10.8, 12.9, 14.7, 16.3, 19.3, 16.4], [5.5, 6.5, 6.8, 5.9, 6.2, 5.1, 6.2]),
        "NN2L5_fwd": ("NN - 2 layer (5 nodes each)", [8.9, 13.0, 16.0, 18.5, 20.4, 23.6, 20.2], [5.9, 6.6, 6.5, 5.7, 5.8, 5.1, 6.1]),
        "NN2L7_fwd": ("NN - 2 layer (7 nodes each)", [9.0, 15.2, 18.1, 21.2, 23.7, 27.4, 23.1], [6.8, 6.8, 6.4, 5.5, 5.6, 4.6, 5.9]),
        "NN3L3_fwd": ("NN - 3 layer (3 nodes each)", [3.4, 8.9, 10.9, 11.2, 12.7, 15.1, 12.9], [4.0, 4.5, 4.3, 3.9, 3.2, 2.3, 3.6]),
        "NN3L5_fwd": ("NN - 3 layer (5 nodes each)", [3.6, 7.4, 8.9, 10.6, 11.6, 13.7, 11.7], [4.5, 4.5, 4.4, 3.5, 3.3, 2.6, 3.6]),
        "NN3L7_fwd": ("NN - 3 layer (7 nodes each)", [3.9, 6.7, 8.3, 8.9, 11.1, 13.2, 10.8], [5.0, 4.7, 4.9, 4.1, 3.9, 3.0, 4.1]),
        "NN3L543_fwd": ("NN - 3 layer (5,4,3 nodes each)", [-0.9, 2.8, 5.6, 6.5, 8.3, 10.6, 8.0], [4.6, 5.1, 4.9, 4.0, 3.9, 2.8, 4.1]),
        "NNavgEW_fwd": ("Equally weighted model (across all NNs)", None, [4.9, 5.4, 5.5, 4.8, 4.7, 3.9, 4.9]),
        "NNavgVL_fwd": ("Inverse val. loss weighted model (across all NNs)", None, [4.8, 5.5, 5.5, 4.9, 4.8, 4.0, 5.0]),
    },
}

TABLE2 = {
    "A. PCA and PLS": {
        "PCA8_macro": ("PCA - first 8 PCs", [-9.8, -2.9, 0.3, 3.0, 3.3, 4.5, 1.8], [-24.3, -12.8, -7.8, -3.8, -2.7, -1.8, -4.7]),
        "PCALN_macro_cp": ("PCA as in Ludvigson and Ng (2009)", [-3.4, 0.2, 1.6, 1.6, -1.4, -4.7, -1.3], [-9.0, -4.7, -3.1, -2.9, -6.0, -10.3, -5.9]),
        "PLS8_macro_cp": ("PLS - 8 components", [-40.7, -19.7, -12.0, -8.2, -2.7, 3.4, -6.4], [-105.0, -69.0, -55.4, -46.3, -33.3, -20.8, -40.7]),
    },
    "B. Penalized linear regressions": {
        "Ridge_macro_cp": ("Ridge (using CP factor)", [-45.3, -23.6, -16.7, -13.2, -3.1, 5.3, -5.6], [-122.6, -82.8, -64.4, -51.7, -35.2, -18.7, -41.3]),
        "Lasso_macro_cp": ("Lasso (using CP factor)", [6.4, 11.2, 12.9, 14.4, 19.6, 23.7, 21.0], [-31.6, -16.6, -10.4, -9.3, -5.9, 6.3, -2.9]),
        "ElasticNet_macro_cp": ("Elastic net (using CP factor)", [6.4, 11.0, 14.3, 15.7, 21.7, 29.1, 22.0], [-33.4, -14.3, -8.5, -4.0, 5.7, 13.1, 2.4]),
        "Ridge_macro_fwd": ("Ridge (using fwd rates directly)", [-52.2, -28.7, -22.7, -18.3, -13.1, -3.5, -15.4], [-146.9, -111.6, -99.8, -87.7, -73.5, -52.9, -79.5]),
        "Lasso_macro_fwd": ("Lasso (using fwd rates directly)", [11.0, 12.0, 12.3, 16.4, 19.9, 23.6, 20.7], [-22.2, -15.1, -8.8, -7.3, -1.4, 1.5, -3.3]),
        "ElasticNet_macro_fwd": ("Elastic net (using fwd rates directly)", [10.2, 14.2, 16.0, 13.2, 19.9, 23.6, 21.0], [-27.8, -15.3, -10.0, -4.9, 2.2, 5.7, -0.6]),
    },
    "C. Regression trees and neural networks": {
        "GBT_macro_fwd": ("Gradient boosted tree", [13.1, 15.9, 18.1, 23.8, 22.5, 25.5, 26.2], [-17.4, -14.0, -9.6, -6.3, -7.7, -11.4, -7.9]),
        "RF_macro_fwd": ("Random forest", [26.7, 21.5, 22.0, 24.4, 20.0, 25.0, 26.6], [-4.2, -12.0, -8.9, -7.0, -6.3, -2.3, -5.9]),
        "ET_macro_fwd": ("Extreme tree", [23.0, 23.4, 22.3, 23.7, 29.9, 29.6, 29.2], [-3.2, -1.3, -1.5, -0.7, -3.3, 2.0, -0.7]),
        "NN1L_macro_direct": ("NN 1 layer (32), fwd rates direct", [6.0, 13.6, 17.8, 22.0, 22.5, 26.5, 22.4], [3.4, 3.2, 8.6, 16.7, 21.1, 28.2, 19.6]),
        "NN2L_macro_direct": ("NN 2 layer (32, 16), fwd rates direct", [16.6, 21.5, 24.9, 28.0, 29.4, 32.3, 29.3], [-37.5, -6.2, -5.5, 1.5, 6.9, 14.5, 3.6]),
        "NN3L_macro_direct": ("NN 3 layer (32, 16, 8), fwd rates direct", [24.8, 26.3, 29.7, 32.0, 31.7, 33.7, 32.5], [-5.7, 2.4, 5.5, 9.0, 9.5, 13.8, 8.8]),
        "NN1L_macro_net": ("NN 1 layer (32), fwd rates net", [8.4, 19.0, 23.8, 25.6, 27.2, 29.5, 27.2], [0.1, 15.0, 15.5, 16.7, 16.0, 22.1, 18.2]),
        "NN2L_macro_net": ("NN 2 layer (32, 16), fwd rates net", [12.1, 15.7, 20.0, 23.5, 25.4, 28.1, 25.1], [-9.3, 1.9, 2.1, 4.0, 7.0, 11.5, 6.5]),
        "NN3L_macro_net": ("NN 3 layer (32, 16, 8), fwd rates net", [7.6, 16.3, 20.2, 23.7, 25.0, 28.1, 25.0], [-13.4, -1.2, -1.2, 1.8, 2.3, 6.1, 2.2]),
        "Ensem1L_direct": ("NN 1 layer group ensem, fwd rates direct", [12.6, 17.3, 21.6, 24.2, 25.9, 29.6, 25.9], [-9.2, 2.4, 8.1, 12.5, 14.1, 16.4, 12.1]),
        "Ensem2L_direct": ("NN 2 layer group ensem (2, 1), fwd rates direct", None, [-2.1, 6.2, 9.5, 12.2, 13.8, 16.7, 12.6]),
        "Ensem1L_net": ("NN 1 layer group ensem, fwd rates net", [20.0, 25.6, 29.5, 31.2, 33.6, 36.3, 34.0], [3.6, 8.9, 11.3, 10.9, 12.9, 17.0, 13.3]),
        "Ensem2L_net": ("NN 2 layer group ensem (2, 1), fwd rates net", [17.3, 23.6, 27.8, 29.8, 31.0, 33.0, 31.6], [-9.5, 2.1, 1.7, 5.8, 8.4, 13.7, 8.0]),
        "Ensem3L_net": ("NN 3 layer group ensem (3, 2, 1), fwd rates net", [13.6, 20.0, 23.7, 26.1, 27.5, 30.7, 27.9], None),
        "NNavgEW_macro": ("Equally weighted model (across all NNs)", None, [7.1, 15.1, 16.2, 18.4, 20.1, 24.0, 20.3]),
        "NNavgVL_macro": ("Inverse val. loss weighted model (across all NNs)", None, [6.0, 14.0, 15.2, 17.4, 19.3, 23.3, 19.4]),
    },
}

# Table 5 / R3, Panel A: annualized CER (%) relative to the EH benchmark.
# Columns: (2y fwd, 2y macro, 10y fwd, 10y macro, all fwd, all macro).
# Models are (yields-only model, macro + yields model).
TABLE5_ORIGINAL = {
    "Neural net": (("NN1L3_fwd", "Ensem1L_net"), [-0.044, -0.002, 2.622, 4.194, 3.555, 5.015]),
    "Extreme tree": (("ET_fwd", "ET_macro_fwd"), [-0.151, -0.022, 2.881, 2.955, 3.266, 3.961]),
}
TABLE5_CORRIGENDUM = {
    "Best performing NN": (("NN2L3_fwd", "NN1L_macro_direct"), [0.29, 0.30, 0.77, 6.20, 1.08, 3.45]),
    "Group-ensemble NN": ((None, "Ensem1L_net"), [None, 0.30, None, 4.48, None, 3.03]),
    "NN model averaged EW": (("NNavgEW_fwd", "NNavgEW_macro"), [0.30, 0.40, 0.66, 5.54, 0.04, 2.06]),
    "NN model averaged VL": (("NNavgVL_fwd", "NNavgVL_macro"), [0.30, 0.41, 0.67, 5.43, 0.03, 1.92]),
}

# Table 6: annualized Sharpe ratios in expansions / recessions.
# Columns: (fwd exp, fwd rec, macro exp, macro rec).
TABLE6 = {
    "PCA (10-year maturity)": (("PCA3_fwd", "PCA8_macro"), "xr10", [0.087, 1.364, -0.118, 0.190]),
    "PCA (2-year maturity)": (("PCA3_fwd", "PCA8_macro"), "xr2", [0.037, 1.524, 0.403, 1.356]),
    "Extreme tree (10-year maturity)": (("ET_fwd", "ET_macro_fwd"), "xr10", [0.261, 0.521, 0.491, 0.555]),
    "Extreme tree (2-year maturity)": (("ET_fwd", "ET_macro_fwd"), "xr2", [0.253, 1.688, 0.740, 1.541]),
    "Neural net (10-year maturity)": (("NN1L3_fwd", "Ensem1L_net"), "xr10", [0.506, 1.769, 0.749, 1.707]),
    "Neural net (2-year maturity)": (("NN1L3_fwd", "Ensem1L_net"), "xr2", [1.077, 2.384, 1.093, 2.098]),
}

# Figure 5 and Figure R1 models
FIGURE5_MODEL = "Ensem1L_net"

# What the paper says about each McCracken-Ng group in Figure 5 (Section 4.3,
# comparing panels (c) and (d)): "all" = important at every maturity, "short" =
# more important for the short end of the curve, "long" = more important for
# the long end, None = not discussed. Quoted findings:
#   "the variables pertaining to inflation, and money and credit are important
#   independent of the maturity considered ... variables related to the stock
#   and labor market are more important for the short-end of the yield curve,
#   while variables pertaining to the categories output & income and orders &
#   inventories become more relevant for the long-end of the curve."
FIGURE5_PAPER_FINDINGS = {
    "Output and income": "long",
    "Labor market": "short",
    "Housing": None,
    "Consumption, orders, and inventories": "long",
    "Money and credit": "all",
    "Interest and exchange rates": None,
    "Prices": "all",
    "Stock market": "short",
}
FIGURE_R1_MODELS = {"fwd": "NN2L3_fwd", "macro": "Ensem1L_net"}


def all_rows(table):
    """Flatten a table dict into (panel, model, label, original, corrigendum)."""
    for panel, rows in table.items():
        for model, (label, orig, corr) in rows.items():
            yield panel, model, label, orig, corr
