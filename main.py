
import argparse
from datetime import datetime
from data_processor import MedicalDataProcessor
from langraph_agents import MedicalAnalysisAgent
from visualizations import MedicalVisualizer
import config

def run_full_analysis():
    """Run complete analysis pipeline"""
    print("🏥 Medical AI Analysis System")
    print("=" * 60)
    
    # Step 1: Load and process data
    print("\n📊 Step 1: Loading and processing data...")
    processor = MedicalDataProcessor()
    processor.clean_data()
    stats = processor.get_statistics()
    
    print(f"✅ Loaded {stats['total_patients']} patients")
    print(f"   Average age: {stats['avg_age']:.1f} years")
    print(f"   Gender distribution: {stats['gender_distribution']}")
    
    # Step 2: Generate visualizations
    print("\n📈 Step 2: Generating visualizations...")
    visualizer = MedicalVisualizer(processor)
    viz_paths = visualizer.create_all_visualizations()
    
    print("✅ Visualizations created:")
    for name, path in viz_paths.items():
        print(f"   - {name}: {path}")
    
    # Step 3: Run AI analysis
    print("\n🤖 Step 3: Running AI analysis with LangGraph...")
    agent = MedicalAnalysisAgent()
    result = agent.run_analysis()
    
    if result.get('error'):
        print(f"❌ Error: {result['error']}")
        return
    
    print("✅ AI analysis complete!")
    
    # Step 4: Save report
    print("\n📝 Step 4: Saving report...")
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    report_path = f"{config.REPORTS_DIR}/medical_report_{timestamp}.txt"
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("MEDICAL PATIENT ANALYSIS REPORT\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("EXECUTIVE SUMMARY\n")
        f.write("-" * 80 + "\n")
        f.write(result['final_report'])
        f.write("\n\n")
        
        f.write("DEMOGRAPHIC ANALYSIS\n")
        f.write("-" * 80 + "\n")
        f.write(result['demographic_analysis'])
        f.write("\n\n")
        
        f.write("CONDITION ANALYSIS\n")
        f.write("-" * 80 + "\n")
        f.write(result['condition_analysis'])
        f.write("\n\n")
        
        f.write("PATTERN INSIGHTS\n")
        f.write("-" * 80 + "\n")
        f.write(result['pattern_insights'])
        f.write("\n\n")
        
        f.write("STATISTICS\n")
        f.write("-" * 80 + "\n")
        for key, value in result['statistics'].items():
            f.write(f"{key}: {value}\n")
    
    print(f"✅ Report saved: {report_path}")
    
    print("\n" + "=" * 60)
    print("✨ Analysis complete! Check the outputs folder for results.")
    print("=" * 60)

def run_quick_stats():
    """Run quick statistics only"""
    print("📊 Quick Statistics\n")
    processor = MedicalDataProcessor()
    processor.clean_data()
    stats = processor.get_statistics()
    
    print(f"Total Patients: {stats['total_patients']}")
    print(f"Average Age: {stats['avg_age']:.1f} years")
    print(f"\nGender Distribution:")
    for gender, count in stats['gender_distribution'].items():
        print(f"  {gender}: {count}")
    
    print(f"\nAge Group Distribution:")
    for age_group, count in stats['age_group_distribution'].items():
        print(f"  {age_group}: {count}")
    
    print(f"\nPatients with Similar Cases: {stats['patients_with_similar_cases']}")
    print(f"Unique Articles: {stats['unique_articles']}")

def main():
    parser = argparse.ArgumentParser(description='Medical AI Analysis System')
    parser.add_argument('--mode', choices=['full', 'stats', 'viz'], 
                       default='full',
                       help='Analysis mode: full (complete), stats (statistics only), viz (visualizations only)')
    
    args = parser.parse_args()
    
    try:
        if args.mode == 'full':
            run_full_analysis()
        elif args.mode == 'stats':
            run_quick_stats()
        elif args.mode == 'viz':
            print("📈 Generating visualizations...")
            processor = MedicalDataProcessor()
            processor.clean_data()
            visualizer = MedicalVisualizer(processor)
            viz_paths = visualizer.create_all_visualizations()
            print("✅ Visualizations created:")
            for name, path in viz_paths.items():
                print(f"   - {name}: {path}")
    
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())