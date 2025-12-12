#!/usr/bin/env python3
"""
Re-identification Attack Comparison: WEAK vs STRONG Anonymization
NEW METRIC: Perfect Match Probability

Metric:
- Only count PERFECT matches (100% = all 5 attributes match)
- Success probability = 1 / number_of_perfect_candidates
- Examples:
  * 1 candidate → 100% certain (1/1 = 1.00)
  * 2 candidates → 50% certain (1/2 = 0.50)  
  * 5 candidates → 20% certain (1/5 = 0.20)
"""

import pandas as pd
import numpy as np
from typing import Dict, List
import json
from datetime import datetime


class ReidentificationAttackPerfectMatch:
    """Performs re-identification attacks using perfect match probability metric."""
    
    def __init__(self):
        """Initialize attack comparison with mapping files."""
        print("Loading mapping files...")
        self.city_postal = self._load_city_postal_mapping()
        self.city_region = self._load_city_region_mapping()
        self.artist_genre = self._load_artist_genre_mapping()
        self.genre_category = self._load_genre_category_mapping()
        self.company_sector = self._load_company_sector_mapping()
        self.company_employment = self._load_company_employment_mapping()
        print("✓ Mappings loaded\n")
    
    def _load_city_postal_mapping(self) -> Dict[str, int]:
        df = pd.read_csv('city_postal_mapping.csv')
        return dict(zip(df['city'], df['postal_code']))
    
    def _load_city_region_mapping(self) -> Dict[str, str]:
        df = pd.read_csv('city_region_mapping.csv')
        return dict(zip(df['city'], df['region']))
    
    def _load_artist_genre_mapping(self) -> Dict[str, str]:
        df = pd.read_csv('artist_genre_mapping.csv')
        return dict(zip(df['artist'], df['genre']))
    
    def _load_genre_category_mapping(self) -> Dict[str, str]:
        df = pd.read_csv('genre_musiccategory_mapping.csv')
        return dict(zip(df['genre'], df['music_category']))
    
    def _load_company_sector_mapping(self) -> Dict[str, str]:
        df = pd.read_csv('company_sector_mapping.csv')
        return dict(zip(df['company'], df['sector']))
    
    def _load_company_employment_mapping(self) -> Dict[str, str]:
        df = pd.read_csv('company_employmentcategory_mapping.csv')
        return dict(zip(df['company'], df['employment_category']))
    
    def calculate_match_score_weak(self, anon_record: pd.Series, public_record: pd.Series) -> float:
        """Calculate match score for WEAK anonymization (5 attributes × 20%)."""
        score = 0.0
        
        # 1. Postal code (20%)
        public_postal = self.city_postal.get(public_record['city'])
        if public_postal == anon_record['postal_code']:
            score += 0.20
        
        # 2. Gender (20%)
        if anon_record['gender'] == public_record['gender']:
            score += 0.20
        
        # 3. Age in range (20%)
        age_min, age_max = map(int, anon_record['age_group'].split('-'))
        if age_min <= public_record['age'] <= age_max:
            score += 0.20
        
        # 4. Music genre (20%)
        public_genre = self.artist_genre.get(public_record['fav_artist'])
        if public_genre == anon_record['fav_genre']:
            score += 0.20
        
        # 5. Employment sector (20%)
        public_sector = self.company_sector.get(public_record['company'])
        if public_sector == anon_record['employment_sector']:
            score += 0.20
        
        return score
    
    def calculate_match_score_strong(self, anon_record: pd.Series, public_record: pd.Series) -> float:
        """Calculate match score for STRONG anonymization (5 attributes × 20%)."""
        score = 0.0
        
        # 1. Region (20%)
        public_region = self.city_region.get(public_record['city'])
        if public_region == anon_record['region']:
            score += 0.20
        
        # 2. Gender (20%)
        if anon_record['gender'] == public_record['gender']:
            score += 0.20
        
        # 3. Age in range (20%)
        age_min, age_max = map(int, anon_record['age_group'].split('-'))
        if age_min <= public_record['age'] <= age_max:
            score += 0.20
        
        # 4. Music category (20%)
        public_artist = public_record['fav_artist']
        public_genre = self.artist_genre.get(public_artist)
        public_category = self.genre_category.get(public_genre)
        if public_category == anon_record['music_category']:
            score += 0.20
        
        # 5. Employment category (20%)
        public_employment = self.company_employment.get(public_record['company'])
        if public_employment == anon_record['employment_category']:
            score += 0.20
        
        return score
    
    def run_attack(self, dataset_a: pd.DataFrame, dataset_b: pd.DataFrame, level: str) -> pd.DataFrame:
        """
        Run re-identification attack using PERFECT MATCH metric.
        
        NEW METRIC:
        - Only count 100% matches (all 5 attributes must match perfectly)
        - Success probability = 1 / number_of_perfect_candidates
        - 1 candidate = 100% certain, 2 = 50% certain, 5 = 20% certain, etc.
        """
        print(f"Running {level} attack on {len(dataset_a)} anonymous records...")
        print(f"  Metric: Perfect matches only (100% score)")
        
        results = []
        
        for _, anon_record in dataset_a.iterrows():
            perfect_matches = []
            
            # Find ALL perfect matches (100% score)
            for _, public_record in dataset_b.iterrows():
                if level == "WEAK":
                    score = self.calculate_match_score_weak(anon_record, public_record)
                else:
                    score = self.calculate_match_score_strong(anon_record, public_record)
                
                # Only consider PERFECT matches
                if score == 1.0:
                    perfect_matches.append(public_record)
            
            # Calculate success probability
            num_candidates = len(perfect_matches)
            
            if num_candidates == 0:
                success_probability = 0.0
                best_match = None
                is_successful = False
            else:
                success_probability = 1.0 / num_candidates
                best_match = perfect_matches[0]
                is_successful = (num_candidates == 1)
            
            result = {
                'record_id': anon_record['record_id'],
                'perfect_candidates': num_candidates,
                'success_probability': success_probability,
                'successfully_reidentified': is_successful
            }
            
            if best_match is not None:
                result['matched_name'] = best_match['name']
            else:
                result['matched_name'] = None
            
            results.append(result)
        
        df_results = pd.DataFrame(results)
        print(f"✓ {level} attack complete\n")
        return df_results
    
    def calculate_statistics(self, results: pd.DataFrame, level: str) -> Dict:
        """Calculate statistics for perfect match metric."""
        total = len(results)
        successful = results['successfully_reidentified'].sum()
        success_rate = (successful / total) * 100
        
        # Perfect match candidates distribution
        avg_candidates = results['perfect_candidates'].mean()
        records_with_0 = len(results[results['perfect_candidates'] == 0])
        records_with_1 = len(results[results['perfect_candidates'] == 1])
        records_with_2_4 = len(results[(results['perfect_candidates'] >= 2) & (results['perfect_candidates'] <= 4)])
        records_with_5plus = len(results[results['perfect_candidates'] >= 5])
        
        # Average success probability
        avg_probability = results['success_probability'].mean()
        
        return {
            'level': level,
            'total_records': total,
            'successfully_reidentified': int(successful),
            'success_rate_pct': round(success_rate, 1),
            'average_success_probability': round(avg_probability, 3),
            'candidate_distribution': {
                'no_perfect_match_0': records_with_0,
                'unique_match_1': records_with_1,
                'ambiguous_2_4': records_with_2_4,
                'highly_ambiguous_5plus': records_with_5plus,
                'average_candidates': round(avg_candidates, 1)
            }
        }
    
    def run_comparison(self):
        """Run full comparison between WEAK and STRONG."""
        print("="*80)
        print("RE-IDENTIFICATION ATTACK: PERFECT MATCH METRIC")
        print("="*80)
        print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("="*80)
        print()
        
        # Load datasets
        print("Loading datasets...")
        weak_a = pd.read_csv('dataset_a_weak.csv')
        strong_a = pd.read_csv('dataset_a_strong.csv')
        dataset_b = pd.read_csv('dataset_b_public.csv')
        print(f"✓ Datasets loaded")
        print(f"  - Dataset A WEAK: {len(weak_a)} records")
        print(f"  - Dataset A STRONG: {len(strong_a)} records")
        print(f"  - Dataset B (public): {len(dataset_b)} records")
        print()
        
        # Run attacks
        weak_results = self.run_attack(weak_a, dataset_b, "WEAK")
        strong_results = self.run_attack(strong_a, dataset_b, "STRONG")
        
        # Calculate statistics
        weak_stats = self.calculate_statistics(weak_results, "WEAK")
        strong_stats = self.calculate_statistics(strong_results, "STRONG")
        
        # Save results
        print("Saving results...")
        weak_results.to_csv('reidentification_results_weak.csv', index=False)
        strong_results.to_csv('reidentification_results_strong.csv', index=False)
        
        stats = {
            'weak': weak_stats,
            'strong': strong_stats,
            'comparison': {
                'success_rate_reduction_pct': round(weak_stats['success_rate_pct'] - strong_stats['success_rate_pct'], 1),
                'protection_effectiveness_pct': round((1 - strong_stats['success_rate_pct'] / weak_stats['success_rate_pct']) * 100, 1) if weak_stats['success_rate_pct'] > 0 else 0
            }
        }
        
        with open('attack_statistics_comparison.json', 'w') as f:
            json.dump(stats, f, indent=2)
        
        print("✓ Results saved\n")
        
        # Print comparison
        self.print_comparison(weak_stats, strong_stats)
        
        return weak_results, strong_results, stats
    
    def print_comparison(self, weak_stats: Dict, strong_stats: Dict):
        """Print formatted comparison results."""
        print("="*80)
        print("ATTACK RESULTS COMPARISON")
        print("="*80)
        print()
        
        print("SUMMARY")
        print("-"*80)
        print(f"{'Metric':<50} {'WEAK':<15} {'STRONG':<15}")
        print("-"*80)
        print(f"{'Total Records':<50} {weak_stats['total_records']:<15} {strong_stats['total_records']:<15}")
        print(f"{'Successfully Re-identified (unique match)':<50} {weak_stats['successfully_reidentified']:<15} {strong_stats['successfully_reidentified']:<15}")
        print(f"{'Success Rate':<50} {weak_stats['success_rate_pct']}%{'':<12} {strong_stats['success_rate_pct']}%{'':<12}")
        print(f"{'Average Success Probability':<50} {weak_stats['average_success_probability']:<15} {strong_stats['average_success_probability']:<15}")
        print("-"*80)
        print()
        
        print("CANDIDATE DISTRIBUTION (Perfect Matches)")
        print("-"*80)
        print(f"{'Category':<50} {'WEAK':<15} {'STRONG':<15}")
        print("-"*80)
        weak_dist = weak_stats['candidate_distribution']
        strong_dist = strong_stats['candidate_distribution']
        print(f"{'No perfect match (0 candidates)':<50} {weak_dist['no_perfect_match_0']:<15} {strong_dist['no_perfect_match_0']:<15}")
        print(f"{'Unique match (1 candidate) ✓ SUCCESS':<50} {weak_dist['unique_match_1']:<15} {strong_dist['unique_match_1']:<15}")
        print(f"{'Ambiguous (2-4 candidates)':<50} {weak_dist['ambiguous_2_4']:<15} {strong_dist['ambiguous_2_4']:<15}")
        print(f"{'Highly ambiguous (5+ candidates)':<50} {weak_dist['highly_ambiguous_5plus']:<15} {strong_dist['highly_ambiguous_5plus']:<15}")
        print(f"{'Average perfect candidates per record':<50} {weak_dist['average_candidates']:<15} {strong_dist['average_candidates']:<15}")
        print("-"*80)
        print()
        
        reduction = weak_stats['success_rate_pct'] - strong_stats['success_rate_pct']
        if weak_stats['success_rate_pct'] > 0:
            effectiveness = (1 - strong_stats['success_rate_pct'] / weak_stats['success_rate_pct']) * 100
        else:
            effectiveness = 0
        
        print("KEY INSIGHTS")
        print("-"*80)
        print(f"• WEAK anonymization: {weak_stats['success_rate_pct']}% re-identification rate")
        print(f"• STRONG anonymization: {strong_stats['success_rate_pct']}% re-identification rate")
        print(f"• Success rate reduction: {reduction} percentage points")
        print(f"• Protection effectiveness: {effectiveness:.1f}% reduction in vulnerability")
        print()
        print(f"• WEAK: {weak_dist['average_candidates']} avg perfect candidates per record")
        print(f"• STRONG: {strong_dist['average_candidates']} avg perfect candidates per record")
        if strong_dist['average_candidates'] > weak_dist['average_candidates']:
            ratio = strong_dist['average_candidates'] / weak_dist['average_candidates'] if weak_dist['average_candidates'] > 0 else float('inf')
            print(f"• Ambiguity increase: {ratio:.1f}x more confusion")
        print()
        
        if effectiveness > 75:
            print("✓  STRONG anonymization creates significant PROTECTION!")
        elif effectiveness > 50:
            print("✓  STRONG anonymization provides moderate protection")
        else:
            print("⚠  Protection improvement is limited")
        
        print()
        print("="*80)
        print("Files saved:")
        print("  - reidentification_results_weak.csv")
        print("  - reidentification_results_strong.csv")
        print("  - attack_statistics_comparison.json")
        print("="*80)


def main():
    """Main entry point."""
    attack = ReidentificationAttackPerfectMatch()
    attack.run_comparison()


if __name__ == "__main__":
    main()
