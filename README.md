# Improving the Reliability of Tool-Augmented LLM Agents for Manufacturing Data Analysis

This repository contains the code, datasets, and evaluation setup for an MSc Data Science dissertation project on improving the reliability of a tool-augmented large language model agent for structured manufacturing data analysis.

The project focuses on a Python-based analytical workflow that uses a hosted NVIDIA model together with schema inspection, database querying, clarification handling, and chart generation. The main aim is to reduce reliability problems such as weak schema matching, wrong analytical routing, unnecessary clarification, and poor final answer formation.

## Repository Structure

```text
EKTA_DISSERTATION/
│
├── app/
│   ├── agent.py
│   ├── app.py
│   ├── bot.py
│   ├── csv_to_db.py
│   ├── evaluate_current_system.py
│   ├── nvidia_client.py
│   ├── qa_reference.py
│   ├── style.css
│   ├── tools.py
│   └── utils.py
│
├── data/
│   ├── ai4i2020.csv
│   ├── ai4i2020.db
│   ├── data_dictionary.json
│   ├── manufacturing_6G_dataset.csv
│   └── manufacturing_6G_dataset.db
│
├── QA/
│   └── my_QA_dataset.xlsx
│
├── requirements.txt
├── .env
└── README.md
```

## Main Files

### `app/app.py`
Main application entry point for the analytical system.

### `app/agent.py`
Core logic for question handling, routing, schema-aware processing, and final answer generation.

### `app/bot.py`
Handles model interaction and the reasoning flow used by the agent.

### `app/nvidia_client.py`
Connects the project to NVIDIA's hosted API.

### `app/tools.py`
Contains tool functions such as database querying and chart support.

### `app/utils.py`
Contains helper functions for schema handling, clarification logic, and other workflow support.

### `app/evaluate_current_system.py`
Runs the hidden benchmark evaluation and produces summary metrics.

### `data/`
Contains the manufacturing datasets in CSV and SQLite database form.

### `QA/my_QA_dataset.xlsx`
Contains the hidden question-answer benchmark used for evaluation. The model is not given access to the benchmark answers during execution. The answers are used only by the evaluation script after the model response has been produced.

## Environment Setup

Create and activate a virtual environment, then install the required packages.

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## API Key Setup

Create a `.env` file in the project root and add your NVIDIA API key:

```env
NVIDIA_API_KEY=your_api_key_here
```

Do not upload the `.env` file to GitHub.

## Running the Application

Run the main application with Streamlit:

```powershell
streamlit run app/app.py
```

## Running the Evaluation

The benchmark evaluation script reads questions from the QA workbook, sends only the question text to the model, compares the returned answer against the hidden expected answer, and records the results.

Run:

```powershell
python app/evaluate_current_system.py
```

## Evaluation Output

The evaluation script produces an Excel workbook containing:
- raw question-level results
- overall accuracy and success rate
- accuracy by question type
- failure frequency
- incorrect cases for inspection

Typical output file:
- `evaluation_results.xlsx`

## Evaluation Metrics

The project evaluates the system using:
- overall accuracy
- success rate
- accuracy by question type
- frequency of major failure types
- latency

This allows the system to be assessed more systematically than by descriptive examples alone.

## Notes

This repository is focused on reliability in manufacturing data analysis rather than broad model comparison.

The analytical workflow is designed to support:
- schema-aware question handling
- clarification decisions
- database querying
- chart generation
- more grounded final responses

The project should be understood as a research prototype rather than a finished industrial product.

## Author

Ekta Sanatkumar Savani  
MSc Data Science  
University of Roehampton
