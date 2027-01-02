"""Data loading module for eICU-CRD from Google BigQuery"""
import pandas as pd
import numpy as np
from pathlib import Path
from google.cloud import bigquery
import logging

from src.config.config import (
    GCP_PROJECT_ID, BQ_BILLING_PROJECT, COHORT_MIN_AGE, COHORT_MIN_ICU_LOS_HOURS,
    COHORT_FIRST_ICU_STAY_ONLY, TARGET_COLUMN, ALL_FEATURES
)

logger = logging.getLogger(__name__)

# BigQuery project and dataset constants for eICU-CRD
BQ_PROJECT_PHYSIONET = "physionet-data"
BQ_DATASET_EICU = f"{BQ_PROJECT_PHYSIONET}.eicu_crd"
BQ_DATASET_EICU_DERIVED = f"{BQ_PROJECT_PHYSIONET}.eicu_crd_derived"

# Local cache path for eICU cohort
EICU_COHORT_CACHE_PATH = Path(__file__).parent.parent.parent / "data" / "cache" / "eicu_cohort.csv"

# ===== eICU-CRD Cohort SQL Query with Clinical Features =====
# Note: eICU uses different table structures than MIMIC-IV
# - vitals: uses itemid (many overlap with MIMIC)
# - labs: uses labname (text-based, not itemid)
# - patientunitstayid: instead of stay_id
# - hospitalid: for partitioning (multi-hospital)
# - actualdischargestatus: for mortality (Expired vs Alive)

EICU_CRD_COHORT_SQL = f"""
WITH cohort_base AS (
  SELECT 
    p.patientunitstayid,
    p.uniquepid as patient_id,
    p.hospitalid,
    p.unittype,
    (CASE WHEN p.age = '> 89' THEN 90 ELSE SAFE_CAST(p.age AS INT64) END) as age,
    CASE WHEN UPPER(p.gender) IN ('M', 'MALE') THEN 1.0 ELSE 0.0 END as gender_M,
    CASE WHEN LOWER(p.hospitaladmitsource) LIKE '%emergency%' OR LOWER(p.hospitaladmitsource) LIKE '%direct admission%' THEN 1.0 ELSE 0.0 END as admission_emergency,
    1.0 as insurance_medicare,
    CASE WHEN p.hospitaldischargestatus = 'Expired' THEN 1 ELSE 0 END as hospital_expire_flag
  FROM `{BQ_DATASET_EICU}.patient` p
  WHERE (CASE WHEN p.age = '> 89' THEN 90 ELSE SAFE_CAST(p.age AS INT64) END) >= {COHORT_MIN_AGE}
    AND (CASE WHEN p.age = '> 89' THEN 90 ELSE SAFE_CAST(p.age AS INT64) END) IS NOT NULL
    AND SAFE_CAST(p.unitdischargeoffset AS INT64) >= ({COHORT_MIN_ICU_LOS_HOURS} * 60)
    AND p.hospitaldischargestatus IN ('Expired', 'Alive')
    AND p.unittype IS NOT NULL
    AND p.patientunitstayid IS NOT NULL
  QUALIFY ROW_NUMBER() OVER (PARTITION BY p.uniquepid ORDER BY p.hospitaldischargeyear, p.patienthealthsystemstayid, SAFE_CAST(p.unitvisitnumber AS INT64), p.patientunitstayid) = 1
),
-- Heart Rate (from vitalperiodic.heartrate)
hr_24h AS (
  SELECT p.patientunitstayid,
    ROUND(AVG(v.heartrate), 2) as heart_rate_mean,
    ROUND(MIN(v.heartrate), 2) as heart_rate_min,
    ROUND(MAX(v.heartrate), 2) as heart_rate_max
  FROM `{BQ_DATASET_EICU}.vitalperiodic` v
  JOIN cohort_base p USING(patientunitstayid)
  WHERE v.heartrate IS NOT NULL
    AND v.heartrate BETWEEN 0 AND 300
    AND v.observationoffset BETWEEN 0 AND 1440  -- First 24 hours
  GROUP BY p.patientunitstayid
),
-- Systolic BP (from vitalperiodic.systemicsystolic)
sbp_24h AS (
  SELECT p.patientunitstayid,
    ROUND(AVG(v.val), 2) as sbp_mean,
    ROUND(MIN(v.val), 2) as sbp_min
  FROM (
    SELECT patientunitstayid, observationoffset, systemicsystolic AS val FROM `{BQ_DATASET_EICU}.vitalperiodic`
    UNION ALL
    SELECT patientunitstayid, observationoffset, noninvasivesystolic AS val FROM `{BQ_DATASET_EICU}.vitalaperiodic`
  ) v
  JOIN cohort_base p USING(patientunitstayid)
  WHERE v.val IS NOT NULL
    AND v.val BETWEEN 0 AND 400
    AND v.observationoffset BETWEEN 0 AND 1440
  GROUP BY p.patientunitstayid
),
-- Mean Arterial Pressure (from vitalperiodic.systemicmean)
mbp_24h AS (
  SELECT p.patientunitstayid,
    ROUND(AVG(v.val), 2) as mbp_mean,
    ROUND(MIN(v.val), 2) as mbp_min
  FROM (
    SELECT patientunitstayid, observationoffset, systemicmean AS val FROM `{BQ_DATASET_EICU}.vitalperiodic`
    UNION ALL
    SELECT patientunitstayid, observationoffset, noninvasivemean AS val FROM `{BQ_DATASET_EICU}.vitalaperiodic`
  ) v
  JOIN cohort_base p USING(patientunitstayid)
  WHERE v.val IS NOT NULL
    AND v.val BETWEEN 0 AND 300
    AND v.observationoffset BETWEEN 0 AND 1440
  GROUP BY p.patientunitstayid
),
-- Respiratory Rate (from vitalperiodic.respiration)
rr_24h AS (
  SELECT p.patientunitstayid,
    ROUND(AVG(v.respiration), 2) as resp_rate_mean,
    ROUND(MAX(v.respiration), 2) as resp_rate_max
  FROM `{BQ_DATASET_EICU}.vitalperiodic` v
  JOIN cohort_base p USING(patientunitstayid)
  WHERE v.respiration IS NOT NULL
    AND v.respiration BETWEEN 0 AND 60
    AND v.observationoffset BETWEEN 0 AND 1440
  GROUP BY p.patientunitstayid
),
-- Temperature (from vitalperiodic.temperature in Celsius)
temp_24h AS (
  SELECT p.patientunitstayid,
    ROUND(AVG(v.temperature), 2) as temperature_mean
  FROM `{BQ_DATASET_EICU}.vitalperiodic` v
  JOIN cohort_base p USING(patientunitstayid)
  WHERE v.temperature IS NOT NULL
    AND v.temperature BETWEEN 25 AND 45
    AND v.observationoffset BETWEEN 0 AND 1440
  GROUP BY p.patientunitstayid
),
-- SpO2 (from vitalperiodic.sao2)
spo2_24h AS (
  SELECT p.patientunitstayid,
    ROUND(AVG(v.sao2), 2) as spo2_mean,
    ROUND(MIN(v.sao2), 2) as spo2_min
  FROM `{BQ_DATASET_EICU}.vitalperiodic` v
  JOIN cohort_base p USING(patientunitstayid)
  WHERE v.sao2 IS NOT NULL
    AND v.sao2 BETWEEN 0 AND 100
    AND v.observationoffset BETWEEN 0 AND 1440
  GROUP BY p.patientunitstayid
),
-- Labs using labname (eICU uses text-based lab names)
-- Creatinine (from lab table - first 24h)
creatinine_24h AS (
  SELECT p.patientunitstayid,
    ROUND(MAX(l.labresult), 2) as creatinine_max
  FROM `{BQ_DATASET_EICU}.lab` l
  JOIN cohort_base p USING(patientunitstayid)
  WHERE LOWER(l.labname) IN ('creatinine')
    AND l.labresult IS NOT NULL
    AND l.labresult BETWEEN 0 AND 10
    AND l.labresultoffset BETWEEN 0 AND 1440
  GROUP BY p.patientunitstayid
),
-- BUN
bun_24h AS (
  SELECT p.patientunitstayid,
    ROUND(MAX(l.labresult), 2) as bun_max
  FROM `{BQ_DATASET_EICU}.lab` l
  JOIN cohort_base p USING(patientunitstayid)
  WHERE LOWER(l.labname) IN ('bun')
    AND l.labresult IS NOT NULL
    AND l.labresult BETWEEN 0 AND 200
    AND l.labresultoffset BETWEEN 0 AND 1440
  GROUP BY p.patientunitstayid
),
-- Sodium
sodium_24h AS (
  SELECT p.patientunitstayid,
    ROUND(MIN(l.labresult), 2) as sodium_min,
    ROUND(MAX(l.labresult), 2) as sodium_max
  FROM `{BQ_DATASET_EICU}.lab` l
  JOIN cohort_base p USING(patientunitstayid)
  WHERE LOWER(l.labname) IN ('sodium')
    AND l.labresult IS NOT NULL
    AND l.labresult BETWEEN 100 AND 160
    AND l.labresultoffset BETWEEN 0 AND 1440
  GROUP BY p.patientunitstayid
),
-- Potassium
potassium_24h AS (
  SELECT p.patientunitstayid,
    ROUND(MAX(l.labresult), 2) as potassium_max
  FROM `{BQ_DATASET_EICU}.lab` l
  JOIN cohort_base p USING(patientunitstayid)
  WHERE LOWER(l.labname) IN ('potassium')
    AND l.labresult IS NOT NULL
    AND l.labresult BETWEEN 0 AND 10
    AND l.labresultoffset BETWEEN 0 AND 1440
  GROUP BY p.patientunitstayid
),
-- Bicarbonate / CO2
bicarbonate_24h AS (
  SELECT p.patientunitstayid,
    ROUND(MIN(l.labresult), 2) as bicarbonate_min
  FROM `{BQ_DATASET_EICU}.lab` l
  JOIN cohort_base p USING(patientunitstayid)
  WHERE LOWER(l.labname) IN ('bicarbonate', 'hco3', 'total co2')
    AND l.labresult IS NOT NULL
    AND l.labresult BETWEEN 0 AND 60
    AND l.labresultoffset BETWEEN 0 AND 1440
  GROUP BY p.patientunitstayid
),
-- Hemoglobin
hemoglobin_24h AS (
  SELECT p.patientunitstayid,
    ROUND(MIN(l.labresult), 2) as hemoglobin_min
  FROM `{BQ_DATASET_EICU}.lab` l
  JOIN cohort_base p USING(patientunitstayid)
  WHERE LOWER(l.labname) IN ('hgb')
    AND l.labresult IS NOT NULL
    AND l.labresult BETWEEN 0 AND 20
    AND l.labresultoffset BETWEEN 0 AND 1440
  GROUP BY p.patientunitstayid
),
-- WBC (White Blood Cell count)
wbc_24h AS (
  SELECT p.patientunitstayid,
    ROUND(MAX(l.labresult), 2) as wbc_max
  FROM `{BQ_DATASET_EICU}.lab` l
  JOIN cohort_base p USING(patientunitstayid)
  WHERE LOWER(l.labname) IN ('wbc x 1000')
    AND l.labresult IS NOT NULL
    AND l.labresult BETWEEN 0 AND 500
    AND l.labresultoffset BETWEEN 0 AND 1440
  GROUP BY p.patientunitstayid
),
-- Platelets
platelets_24h AS (
  SELECT p.patientunitstayid,
    ROUND(MIN(l.labresult), 2) as platelet_min
  FROM `{BQ_DATASET_EICU}.lab` l
  JOIN cohort_base p USING(patientunitstayid)
  WHERE LOWER(l.labname) IN ('platelets x 1000')
    AND l.labresult IS NOT NULL
    AND l.labresult BETWEEN 0 AND 1000
    AND l.labresultoffset BETWEEN 0 AND 1440
  GROUP BY p.patientunitstayid
),
-- Lactate
lactate_24h AS (
  SELECT p.patientunitstayid,
    ROUND(MAX(l.labresult), 2) as lactate_max
  FROM `{BQ_DATASET_EICU}.lab` l
  JOIN cohort_base p USING(patientunitstayid)
  WHERE LOWER(l.labname) IN ('lactate')
    AND l.labresult IS NOT NULL
    AND l.labresult BETWEEN 0 AND 50
    AND l.labresultoffset BETWEEN 0 AND 1440
  GROUP BY p.patientunitstayid
),
-- Total Bilirubin
bilirubin_24h AS (
  SELECT p.patientunitstayid,
    ROUND(MAX(l.labresult), 2) as bilirubin_total_max
  FROM `{BQ_DATASET_EICU}.lab` l
  JOIN cohort_base p USING(patientunitstayid)
  WHERE LOWER(l.labname) IN ('total bilirubin')
    AND l.labresult IS NOT NULL
    AND l.labresult BETWEEN 0 AND 50
    AND l.labresultoffset BETWEEN 0 AND 1440
  GROUP BY p.patientunitstayid
),
-- INR (International Normalized Ratio)
inr_24h AS (
  SELECT p.patientunitstayid,
    ROUND(MAX(l.labresult), 2) as inr_max
  FROM `{BQ_DATASET_EICU}.lab` l
  JOIN cohort_base p USING(patientunitstayid)
  WHERE LOWER(l.labname) IN ('pt - inr')
    AND l.labresult IS NOT NULL
    AND l.labresult BETWEEN 0 AND 20
    AND l.labresultoffset BETWEEN 0 AND 1440
  GROUP BY p.patientunitstayid
),
-- Albumin
albumin_24h AS (
  SELECT p.patientunitstayid,
    ROUND(MIN(l.labresult), 2) as albumin_min
  FROM `{BQ_DATASET_EICU}.lab` l
  JOIN cohort_base p USING(patientunitstayid)
  WHERE LOWER(l.labname) IN ('albumin')
    AND l.labresult IS NOT NULL
    AND l.labresult BETWEEN 0 AND 10
    AND l.labresultoffset BETWEEN 0 AND 1440
  GROUP BY p.patientunitstayid
),
-- Glucose (from lab, not vitals in eICU)
glucose_24h AS (
  SELECT p.patientunitstayid,
    ROUND(AVG(l.labresult), 2) as glucose_mean
  FROM `{BQ_DATASET_EICU}.lab` l
  JOIN cohort_base p USING(patientunitstayid)
  WHERE LOWER(l.labname) IN ('glucose', 'bedside glucose')
    AND l.labresult IS NOT NULL
    AND l.labresult BETWEEN 0 AND 1000
    AND l.labresultoffset BETWEEN 0 AND 1440
  GROUP BY p.patientunitstayid
)
SELECT 
  cb.patientunitstayid,
  cb.patient_id,
  cb.hospitalid,
  cb.unittype,
  cb.age, 
  cb.gender_M, 
  cb.admission_emergency, 
  cb.insurance_medicare,
  cb.hospital_expire_flag,
  COALESCE(hr.heart_rate_mean, 0) as heart_rate_mean,
  COALESCE(hr.heart_rate_min, 0) as heart_rate_min,
  COALESCE(hr.heart_rate_max, 0) as heart_rate_max,
  COALESCE(sbp.sbp_mean, 0) as sbp_mean,
  COALESCE(sbp.sbp_min, 0) as sbp_min,
  COALESCE(mbp.mbp_mean, 0) as mbp_mean,
  COALESCE(mbp.mbp_min, 0) as mbp_min,
  COALESCE(rr.resp_rate_mean, 0) as resp_rate_mean,
  COALESCE(rr.resp_rate_max, 0) as resp_rate_max,
  COALESCE(temp.temperature_mean, 0) as temperature_mean,
  COALESCE(spo2.spo2_mean, 0) as spo2_mean,
  COALESCE(spo2.spo2_min, 0) as spo2_min,
  COALESCE(glucose.glucose_mean, 0) as glucose_mean,
  COALESCE(creatinine.creatinine_max, 0) as creatinine_max,
  COALESCE(bun.bun_max, 0) as bun_max,
  COALESCE(sodium.sodium_min, 0) as sodium_min,
  COALESCE(sodium.sodium_max, 0) as sodium_max,
  COALESCE(potassium.potassium_max, 0) as potassium_max,
  COALESCE(bicarbonate.bicarbonate_min, 0) as bicarbonate_min,
  COALESCE(hemoglobin.hemoglobin_min, 0) as hemoglobin_min,
  COALESCE(wbc.wbc_max, 0) as wbc_max,
  COALESCE(platelets.platelet_min, 0) as platelet_min,
  COALESCE(lactate.lactate_max, 0) as lactate_max,
  COALESCE(bilirubin.bilirubin_total_max, 0) as bilirubin_total_max,
  COALESCE(inr.inr_max, 0) as inr_max,
  COALESCE(albumin.albumin_min, 0) as albumin_min,
  0 as sofa_score,
  0 as sapsii_score,
  0 as charlson_index
FROM cohort_base cb
LEFT JOIN hr_24h hr ON cb.patientunitstayid = hr.patientunitstayid
LEFT JOIN sbp_24h sbp ON cb.patientunitstayid = sbp.patientunitstayid
LEFT JOIN mbp_24h mbp ON cb.patientunitstayid = mbp.patientunitstayid
LEFT JOIN rr_24h rr ON cb.patientunitstayid = rr.patientunitstayid
LEFT JOIN temp_24h temp ON cb.patientunitstayid = temp.patientunitstayid
LEFT JOIN spo2_24h spo2 ON cb.patientunitstayid = spo2.patientunitstayid
LEFT JOIN glucose_24h glucose ON cb.patientunitstayid = glucose.patientunitstayid
LEFT JOIN creatinine_24h creatinine ON cb.patientunitstayid = creatinine.patientunitstayid
LEFT JOIN bun_24h bun ON cb.patientunitstayid = bun.patientunitstayid
LEFT JOIN sodium_24h sodium ON cb.patientunitstayid = sodium.patientunitstayid
LEFT JOIN potassium_24h potassium ON cb.patientunitstayid = potassium.patientunitstayid
LEFT JOIN bicarbonate_24h bicarbonate ON cb.patientunitstayid = bicarbonate.patientunitstayid
LEFT JOIN hemoglobin_24h hemoglobin ON cb.patientunitstayid = hemoglobin.patientunitstayid
LEFT JOIN wbc_24h wbc ON cb.patientunitstayid = wbc.patientunitstayid
LEFT JOIN platelets_24h platelets ON cb.patientunitstayid = platelets.patientunitstayid
LEFT JOIN lactate_24h lactate ON cb.patientunitstayid = lactate.patientunitstayid
LEFT JOIN bilirubin_24h bilirubin ON cb.patientunitstayid = bilirubin.patientunitstayid
LEFT JOIN inr_24h inr ON cb.patientunitstayid = inr.patientunitstayid
LEFT JOIN albumin_24h albumin ON cb.patientunitstayid = albumin.patientunitstayid
ORDER BY cb.patient_id
"""

def load_from_bigquery(billing_project=None):
    """
    Load eICU-CRD cohort from Google BigQuery.
    
    Args:
        billing_project (str): GCP billing project ID. Defaults to GCP_PROJECT_ID.
    
    Returns:
        pd.DataFrame: eICU-CRD cohort DataFrame with 31+ clinical features
    """
    if billing_project is None:
        billing_project = GCP_PROJECT_ID
    
    logger.info(f"Connecting to BigQuery (project: {billing_project})")
    client = bigquery.Client(project=billing_project)
    
    logger.info("Running eICU-CRD cohort query...")
    logger.info("Note: This query uses eicu_crd (raw vitals/labs) and may take 5-15 minutes")
    
    job_config = bigquery.QueryJobConfig(use_query_cache=False)
    query_job = client.query(EICU_CRD_COHORT_SQL, job_config=job_config)
    
    df = query_job.to_dataframe()
    logger.info(f"Cohort loaded: {len(df)} rows, {len(df.columns)} columns")
    
    return df

def load_dataset_with_df(use_cache=True, billing_project=None):
    """
    Load eICU-CRD dataset with cache-first strategy.
    
    Args:
        use_cache (bool): If True, load from cache if available. Defaults to True.
        billing_project (str): GCP billing project for BigQuery. Defaults to GCP_PROJECT_ID.
    
    Returns:
        tuple: (df, X, y) where df is full DataFrame, X is features, y is target
    """
    # Try cache first
    if use_cache and EICU_COHORT_CACHE_PATH.exists():
        logger.info(f"Loading eICU cohort from cache: {EICU_COHORT_CACHE_PATH}")
        df = pd.read_csv(EICU_COHORT_CACHE_PATH)
    else:
        # Load from BigQuery
        df = load_from_bigquery(billing_project=billing_project)
        # Save to cache
        EICU_COHORT_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(EICU_COHORT_CACHE_PATH, index=False)
        logger.info(f"eICU cohort cached to: {EICU_COHORT_CACHE_PATH}")
    
    # Extract features and target
    # Use same feature list as MIMIC-IV for consistency
    feature_cols = [col for col in ALL_FEATURES if col in df.columns]
    missing_features = set(ALL_FEATURES) - set(feature_cols)
    if missing_features:
        logger.warning(f"Missing features in eICU: {missing_features}")
    
    X = df[feature_cols].values
    y = df[TARGET_COLUMN].values if TARGET_COLUMN in df.columns else None
    
    logger.info(f"eICU dataset: {X.shape[0]} patients, {X.shape[1]} features")
    if y is not None:
        logger.info(f"Target distribution: {np.bincount(y.astype(int))}")
    
    return df, X, y

def load_dataset(use_cache=True, billing_project=None):
    """
    Convenience wrapper to load features and target only.
    
    Args:
        use_cache (bool): Use cached cohort if available
        billing_project (str): GCP billing project
    
    Returns:
        tuple: (X, y) numpy arrays
    """
    _, X, y = load_dataset_with_df(use_cache=use_cache, billing_project=billing_project)
    return X, y

def get_feature_names(df=None):
    """
    Get feature names from dataset or config.
    
    Args:
        df (pd.DataFrame, optional): DataFrame to extract features from.
    
    Returns:
        list: Feature column names
    """
    if df is not None:
        return [col for col in ALL_FEATURES if col in df.columns]
    return ALL_FEATURES

def get_hospital_list(use_cache=True, billing_project=None, top_n=7):
    """
    Get list of top hospitals by patient count in eICU-CRD for partitioning.
    
    Args:
        use_cache (bool): Use cached cohort if available
        billing_project (str): GCP billing project
        top_n (int): Number of top hospitals to return
    
    Returns:
        list: List of hospital IDs
    """
    _, df = load_dataset_with_df(use_cache=use_cache, billing_project=billing_project)
    
    if 'hospitalid' not in df.columns:
        logger.warning("hospitalid column not found in eICU cohort")
        return []
    
    hospital_counts = df['hospitalid'].value_counts().head(top_n)
    hospitals = hospital_counts.index.tolist()
    
    logger.info(f"Top {top_n} hospitals by patient count:")
    for h, count in zip(hospitals, hospital_counts.values):
        logger.info(f"  Hospital {h}: {count} patients")
    
    return hospitals
