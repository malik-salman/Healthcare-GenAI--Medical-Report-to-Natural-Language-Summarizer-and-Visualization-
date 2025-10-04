# 🏥 Medical AI Analysis System

A high-quality Gen AI project that analyzes medical patient data using **LangGraph**, **Gemini AI**, and generates comprehensive reports with visualizations.

## 🌟 Features

- **🤖 AI-Powered Analysis**: Uses LangGraph workflow with multiple specialized agents
- **📊 Comprehensive Visualizations**: Interactive charts and statistical plots
- **🔍 Advanced Search**: Filter patients by conditions, age, and gender
- **📝 Automated Reports**: AI-generated executive summaries and insights
- **💻 Interactive Dashboard**: Beautiful Streamlit interface
- **⚡ High Performance**: Efficient data processing with Pandas

## 🏗️ Architecture

### LangGraph Workflow
```
┌─────────────┐
│ Load Data   │
└──────┬──────┘
       │
       ▼
┌─────────────────────┐
│ Analyze Demographics│
└──────┬──────────────┘
       │
       ▼
┌─────────────────────┐
│ Analyze Conditions  │
└──────┬──────────────┘
       │
       ▼
┌─────────────────────┐
│ Identify Patterns   │
└──────┬──────────────┘
       │
       ▼
┌─────────────────────┐
│ Generate Report     │
└─────────────────────┘
```

### Project Structure
```
medical-ai-analyzer/
│
├── dataset/
│   └── PMC-Patients.csv          # Patient data
│
├── outputs/
│   ├── reports/                  # Generated reports
│   └── charts/                   # Visualization files
│
├── .env                          # Environment variables
├── requirements.txt              # Dependencies
├── config.py                     # Configuration
├── data_processor.py             # Data processing
├── langraph_agents.py            # LangGraph workflow
├── visualizations.py             # Chart generation
├── app.py                       # Streamlit dashboard
├── main.py                      # CLI runner
└── README.md                    # Documentation
```

## 🚀 Quick Start

### 1. Clone and Setup

```bash
# Create project directory
mkdir medical-ai-analyzer
cd medical-ai-analyzer

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment

Create a `.env` file:
```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### 3. Add Your Dataset

Place your `PMC-Patients.csv` in the `dataset/` folder.

### 4. Run the Application

#### Option A: Streamlit Dashboard (Recommended)
```bash
streamlit run app.py
```

#### Option B: Command Line
```bash
# Full analysis
python main.py --mode full

# Quick statistics only
python main.py --mode stats

# Visualizations only
python main.py --mode viz
```

## 📊 Dataset Requirements

The CSV should contain these columns:
- `patient_id`: Unique identifier
- `patient_uid`: Patient UID
- `PMID`: PubMed ID
- `file_path`: Path to source file
- `title`: Article title
- `patient`: Patient description (main analysis field)
- `age`: Patient age
- `gender`: Patient gender
- `relevant_articles`: Related articles
- `similar_patients`: Similar patient cases

## 🎯 Key Capabilities

### 1. Data Processing
- Automatic data cleaning and preprocessing
- Age group categorization
- Medical condition extraction
- Missing value handling

### 2. AI Analysis with LangGraph
- **Demographic Agent**: Analyzes age, gender distributions
- **Condition Agent**: Identifies and analyzes medical conditions
- **Pattern Agent**: Discovers trends and correlations
- **Report Agent**: Generates comprehensive summaries

### 3. Visualizations
- Age distribution histograms
- Gender distribution pie charts
- Condition frequency bar charts
- Age-gender heatmaps
- Interactive Plotly dashboards

### 4. Advanced Features
- Patient search with multiple filters
- Export reports as TXT/CSV
- Real-time data updates
- Responsive web interface

## 🔧 Configuration

Edit `config.py` to customize:

```python
# Model settings
MODEL_NAME = "gemini-2.0-flash-exp"
TEMPERATURE = 0.7
MAX_TOKENS = 2048

# Analysis settings
TOP_CONDITIONS = 10
AGE_BINS = [0, 18, 35, 50, 65, 100]
AGE_LABELS = ['Pediatric', 'Young Adult', 'Adult', 'Senior', 'Elderly']
```

## 📈 Example Outputs

### Console Output
```
🏥 Medical AI Analysis System
============================================================

📊 Step 1: Loading and processing data...
✅ Loaded 1000 patients
   Average age: 52.3 years
   Gender distribution: {'Male': 600, 'Female': 380, 'Unknown': 20}

📈 Step 2: Generating visualizations...
✅ Visualizations created:
   - age_distribution: outputs/charts/age_distribution.png
   - gender_distribution: outputs/charts/gender_distribution.png

🤖 Step 3: Running AI analysis with LangGraph...
✅ AI analysis complete!

📝 Step 4: Saving report...
✅ Report saved: outputs/reports/medical_report_20250104_143022.txt

✨ Analysis complete! Check the outputs folder for results.
```

### Generated Report Structure
```
EXECUTIVE SUMMARY
- Key findings and insights
- Patient population overview
- Critical recommendations

DEMOGRAPHIC ANALYSIS
- Age distribution patterns
- Gender breakdowns
- Population characteristics

CONDITION ANALYSIS
- Most common conditions
- Prevalence rates
- Clinical significance

PATTERN INSIGHTS
- Identified trends
- Risk factors
- Research opportunities
```

## 🛠️ Troubleshooting

### Common Issues

**API Key Error**
```bash
# Verify .env file
cat .env

# Check API key is loaded
python -c "from dotenv import load_dotenv; import os; load_dotenv(); print(os.getenv('GEMINI_API_KEY'))"
```

**Import Errors**
```bash
# Reinstall dependencies
pip install -r requirements.txt --upgrade
```

**Data Loading Issues**
```bash
# Verify CSV path
ls dataset/PMC-Patients.csv

# Check CSV format
python -c "import pandas as pd; df = pd.read_csv('dataset/PMC-Patients.csv'); print(df.columns)"
```

## 🎓 Learning Resources

- [LangGraph Documentation](https://langchain-ai.github.io/langgraph/)
- [Gemini API Guide](https://ai.google.dev/docs)
- [Streamlit Docs](https://docs.streamlit.io/)
- [Pandas Guide](https://pandas.pydata.org/docs/)

## 🚀 Future Enhancements

- [ ] Add more visualization types (network graphs, 3D plots)
- [ ] Implement patient similarity matching
- [ ] Add export to PDF reports
- [ ] Include time-series analysis
- [ ] Multi-language support
- [ ] Real-time data streaming
- [ ] Integration with EHR systems

## 📝 License

MIT License - Feel free to use and modify for your projects!

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📧 Contact

For questions or suggestions, please open an issue on GitHub.

---

**Built with ❤️ using LangGraph, Gemini AI, and Streamlit**