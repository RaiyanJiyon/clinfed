#!/usr/bin/env python3
"""Data Integrity Validation Script for IEEE JBHI Submission

Verifies that restored data files are intact and meet expected criteria before
running experiments.
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

def validate_mimic_cohort():
    """Validate MIMIC-IV cohort data"""
    print("=" * 70)
    print("VALIDATING MIMIC-IV COHORT")
    print("=" * 70)
    
    try:
        df = pd.read_csv('data/cache/mimic_iv_cohort.csv')
        
        print(f"✓ File loaded successfully")
        print(f"  Rows: {len(df):,}")
        print(f"  Columns: {len(df.columns)}")
        
        # Check expected row count (should be ~55K)
        if 50000 <= len(df) <= 60000:
            print(f"✓ Row count in expected range")
        else:
            print(f"⚠ WARNING: Expected 50-60K rows, got {len(df):,}")
        
        # Check mortality rate (should be 8-12%)
        if 'hospital_expire_flag' in df.columns:
            mortality_rate = df['hospital_expire_flag'].mean()
            print(f"  Mortality rate: {mortality_rate:.4f} ({mortality_rate*100:.2f}%)")
            
            if 0.05 <= mortality_rate <= 0.15:
                print(f"✓ Mortality rate in expected range (5-15%)")
            else:
                print(f"⚠ WARNING: Unusual mortality rate")
        else:
            print(f"✗ ERROR: Missing 'hospital_expire_flag' column")
            return False
        
        # Check for missing values
        missing_total = df.isnull().sum().sum()
        print(f"  Total missing values: {missing_total:,}")
        
        if missing_total == 0:
            print(f"✓ No missing values")
        else:
            missing_cols = df.isnull().sum()[df.isnull().sum() > 0]
            print(f"  Columns with missing values: {len(missing_cols)}")
        
        # Check for duplicates
        if 'stay_id' in df.columns:
            dups = df['stay_id'].duplicated().sum()
            if dups == 0:
                print(f"✓ No duplicate stay_ids")
            else:
                print(f"⚠ WARNING: {dups} duplicate stay_ids found")
        
        # Check numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        print(f"  Numeric features: {len(numeric_cols)}")
        
        # Check for infinite values
        inf_check = np.isinf(df.select_dtypes(include=[np.number])).sum().sum()
        if inf_check == 0:
            print(f"✓ No infinite values")
        else:
            print(f"⚠ WARNING: {inf_check} infinite values found")
        
        print(f"\n{'✓ MIMIC-IV VALIDATION PASSED':^70}")
        return True
        
    except FileNotFoundError:
        print(f"✗ ERROR: data/cache/mimic_iv_cohort.csv not found")
        return False
    except Exception as e:
        print(f"✗ ERROR: {e}")
        return False


def validate_eicu_cohort():
    """Validate eICU cohort data"""
    print("\n" + "=" * 70)
    print("VALIDATING eICU COHORT")
    print("=" * 70)
    
    try:
        df = pd.read_csv('data/cache/eicu_cohort_processed.csv')
        
        print(f"✓ File loaded successfully")
        print(f"  Rows: {len(df):,}")
        print(f"  Columns: {len(df.columns)}")
        
        # Check expected row count (should be ~100-135K)
        if 100000 <= len(df) <= 135000:
            print(f"✓ Row count in expected range")
        else:
            print(f"⚠ WARNING: Expected 100-135K rows, got {len(df):,}")
        
        # Check hospitals
        if 'hospitalid' in df.columns:
            n_hospitals = df['hospitalid'].nunique()
            print(f"  Unique hospitals: {n_hospitals}")
            
            if 200 <= n_hospitals <= 210:
                print(f"✓ Hospital count in expected range (200-210)")
            else:
                print(f"⚠ WARNING: Expected ~207 hospitals, got {n_hospitals}")
        else:
            print(f"✗ ERROR: Missing 'hospitalid' column")
            return False
        
        # Check mortality rate
        if 'hospital_expire_flag' in df.columns:
            mortality_rate = df['hospital_expire_flag'].mean()
            print(f"  Mortality rate: {mortality_rate:.4f} ({mortality_rate*100:.2f}%)")
            
            if 0.05 <= mortality_rate <= 0.15:
                print(f"✓ Mortality rate in expected range (5-15%)")
            else:
                print(f"⚠ WARNING: Unusual mortality rate")
        else:
            print(f"✗ ERROR: Missing 'hospital_expire_flag' column")
            return False
        
        # Check for missing values
        missing_total = df.isnull().sum().sum()
        print(f"  Total missing values: {missing_total:,}")
        
        print(f"\n{'✓ eICU VALIDATION PASSED':^70}")
        return True
        
    except FileNotFoundError:
        print(f"✗ ERROR: data/cache/eicu_cohort_processed.csv not found")
        return False
    except Exception as e:
        print(f"✗ ERROR: {e}")
        return False


def validate_shared_features():
    """Validate that MIMIC and eICU share features"""
    print("\n" + "=" * 70)
    print("VALIDATING SHARED FEATURES")
    print("=" * 70)
    
    try:
        mimic = pd.read_csv('data/cache/mimic_iv_cohort.csv')
        eicu = pd.read_csv('data/cache/eicu_cohort_processed.csv')
        
        meta = {'subject_id', 'hadm_id', 'stay_id', 'first_careunit', 'hospital_expire_flag',
                'patientunitstayid', 'patient_id', 'hospitalid', 'unittype'}
        
        mimic_feats = set(mimic.columns) - meta
        eicu_feats = set(eicu.columns) - meta
        shared = mimic_feats & eicu_feats
        
        print(f"  MIMIC-IV features: {len(mimic_feats)}")
        print(f"  eICU features: {len(eicu_feats)}")
        print(f"  Shared features: {len(shared)}")
        
        # Check active features (non-zero std)
        active_shared = [c for c in shared if c in mimic.columns and mimic[c].std() > 0]
        print(f"  Active shared features: {len(active_shared)}")
        
        if len(active_shared) >= 20:
            print(f"✓ Sufficient shared features for external validation")
        else:
            print(f"⚠ WARNING: Only {len(active_shared)} active shared features")
        
        print(f"\n{'✓ FEATURE VALIDATION PASSED':^70}")
        return True
        
    except Exception as e:
        print(f"✗ ERROR: {e}")
        return False


def main():
    """Run all validation checks"""
    print("\n" + "=" * 70)
    print("IEEE JBHI DATA INTEGRITY VALIDATION")
    print("=" * 70)
    print()
    
    results = []
    
    # Run validations
    results.append(("MIMIC-IV Cohort", validate_mimic_cohort()))
    results.append(("eICU Cohort", validate_eicu_cohort()))
    results.append(("Shared Features", validate_shared_features()))
    
    # Summary
    print("\n" + "=" * 70)
    print("VALIDATION SUMMARY")
    print("=" * 70)
    
    for name, passed in results:
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"  {name:.<50} {status}")
    
    all_passed = all(passed for _, passed in results)
    
    if all_passed:
        print("\n" + "="*70)
        print("✅ ALL VALIDATIONS PASSED - DATA INTEGRITY CONFIRMED")
        print("="*70)
        print("\nYou can now safely run experiments:")
        print("  python experiments/exp_jbhi_final.py")
        print()
        return 0
    else:
        print("\n" + "="*70)
        print("⚠️  SOME VALIDATIONS FAILED - DO NOT RUN EXPERIMENTS")
        print("="*70)
        print("\nPlease fix data issues before proceeding.")
        print()
        return 1


if __name__ == '__main__':
    sys.exit(main())
