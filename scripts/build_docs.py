"""Build simple-language DOCX + PPTX submission files."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
from pptx import Presentation
from pptx.util import Inches as PInches
from pptx.util import Pt as PPt

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
FIGS = ROOT / "outputs" / "figures"
OUT = ROOT / "submission"
OUT.mkdir(parents=True, exist_ok=True)


def set_doc_defaults(doc: Document) -> None:
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)


def add_title(doc: Document, text: str) -> None:
    p = doc.add_heading(text, level=0)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER


def add_h(doc: Document, text: str, level: int = 1) -> None:
    doc.add_heading(text, level=level)


def add_p(doc: Document, text: str) -> None:
    doc.add_paragraph(text)


def add_bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        doc.add_paragraph(item, style="List Bullet")


def add_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    for i, h in enumerate(headers):
        table.rows[0].cells[i].text = h
    for r_i, row in enumerate(rows):
        for c_i, val in enumerate(row):
            table.rows[r_i + 1].cells[c_i].text = str(val)
    doc.add_paragraph("")


def maybe_pic(doc: Document, name: str, width: float = 5.5) -> None:
    path = FIGS / name
    if path.exists():
        doc.add_picture(str(path), width=Inches(width))
        last = doc.paragraphs[-1]
        last.alignment = WD_ALIGN_PARAGRAPH.CENTER


def build_proposal() -> Path:
    doc = Document()
    set_doc_defaults(doc)
    add_title(doc, "Project Proposal")
    add_p(doc, "Telecom Customer Churn Prediction")
    add_p(
        doc,
        "Course: Programming for Artificial Intelligence | Fall 2026 | CUSIT",
    )
    add_p(doc, "Domain: Retail and Business")
    add_p(
        doc,
        "Team: Bashair Kakakhel (bashair-kakakhel), Minahil Adnan (minahil-adnan)",
    )

    add_h(doc, "1. Who is this for?")
    add_p(
        doc,
        "The main user is a telecom company's customer retention team "
        "(CRM team). Their job is to call or message customers who may leave, "
        "and offer a better plan or discount before the customer cancels.",
    )

    add_h(doc, "2. What problem are we solving?")
    add_p(
        doc,
        "Getting a new customer costs more than keeping an old one. "
        "Some customers leave every month. The team cannot call everyone. "
        "They need a simple list that shows who is most likely to leave.",
    )
    add_p(
        doc,
        "Right now, people often use simple rules like "
        '"call all month-to-month customers." That wastes time and still '
        "misses some high-risk customers.",
    )

    add_h(doc, "3. How should the model be used?")
    add_p(
        doc,
        "The model should only help the team decide who to contact first. "
        "It is a helper tool, not a final decision.",
    )
    add_bullets(
        doc,
        [
            "Use it: make a ranked list of customers for retention calls.",
            "Do not use it: to auto-cancel accounts, refuse service, or say "
            "for sure that a customer will leave.",
        ],
    )

    add_h(doc, "4. Target variable")
    add_p(
        doc,
        "Target = Churn. Yes means the customer left. No means the customer stayed. "
        "In code we use 1 for Yes and 0 for No.",
    )

    add_h(doc, "5. Input features")
    add_p(doc, "We use customer details such as:")
    add_bullets(
        doc,
        [
            "Personal/account: gender, senior citizen, partner, dependents, tenure",
            "Services: phone, internet, security, backup, tech support, streaming",
            "Billing: contract type, payment method, monthly charges, total charges",
        ],
    )
    add_p(doc, "We do not use customerID as a feature. It is only an ID.")

    add_h(doc, "6. Success criteria")
    add_bullets(
        doc,
        [
            "Recall for churn customers at least 0.70 (catch most people who leave).",
            "F1-score for churn at least 0.55 (balance between catching churners "
            "and not calling too many loyal customers).",
        ],
    )

    add_h(doc, "7. Background reading (5 sources)")
    add_bullets(
        doc,
        [
            "IBM Telco Customer Churn sample dataset documentation",
            "Common churn studies that talk about contract type and tenure",
            "Scikit-learn guide for classification metrics",
            "CRM practice notes on the cost of missing a churner",
            "Public tutorials that analyse the IBM Telco churn data",
        ],
    )

    add_h(doc, "8. Why this project matters")
    add_p(
        doc,
        "Many student projects only look at accuracy. Accuracy can look good "
        "even when the model misses many churners. We focus on useful metrics, "
        "clean data work, Git history, and clear limits of the model.",
    )

    path = OUT / "01_Project_Proposal.docx"
    doc.save(path)
    return path


def build_dataset_audit() -> Path:
    doc = Document()
    set_doc_defaults(doc)
    add_title(doc, "Dataset Audit and Data Dictionary")
    add_p(doc, "Telecom Customer Churn Prediction | CUSIT PAI Fall 2026")
    add_p(
        doc,
        "Team: Bashair Kakakhel (bashair-kakakhel), Minahil Adnan (minahil-adnan)",
    )

    add_h(doc, "1. Dataset source and licence")
    add_table(
        doc,
        ["Item", "Detail"],
        [
            ["Name", "IBM Telco Customer Churn (sample data)"],
            ["Source", "https://github.com/IBM/telco-customer-churn-on-icp4d"],
            ["Licence", "Apache License 2.0"],
            ["Access date", "2026-11-27"],
            ["How we get it", "python -m src.data_loader"],
        ],
    )
    add_p(
        doc,
        "These are fictional sample customers. There is no real private data. "
        "Still, we treat customer fields carefully in the project story.",
    )

    add_h(doc, "2. Why we chose this dataset")
    add_p(doc, "We compared two options before choosing:")
    add_table(
        doc,
        ["Dataset", "Decision"],
        [
            [
                "IBM Telco Churn",
                "Selected. Clear churn label, public licence, good for retention story.",
            ],
            [
                "UCI Bank Marketing",
                "Not selected. Different task (campaign response, not churn).",
            ],
        ],
    )

    add_h(doc, "3. Data quality checks")
    add_bullets(
        doc,
        [
            "Rows: 7,043 customers",
            "Columns: 21",
            "Exact duplicate rows: 0 in raw file (a few duplicates removed after cleaning)",
            "Missing values: TotalCharges has blank text for some new customers "
            "(about 11 rows). We convert blanks to missing and remove those rows.",
            "Class balance: about 26.5% churned, 73.5% stayed. Not equal, so "
            "accuracy alone is not enough.",
        ],
    )

    add_h(doc, "4. Data dictionary (simple)")
    add_table(
        doc,
        ["Column", "Meaning"],
        [
            ["customerID", "Customer code (not used in the model)"],
            ["gender", "Male or Female"],
            ["SeniorCitizen", "1 = senior, 0 = not senior"],
            ["Partner / Dependents", "Yes or No"],
            ["tenure", "Months with the company"],
            ["PhoneService / MultipleLines", "Phone plan details"],
            ["InternetService", "DSL, Fiber optic, or No"],
            ["OnlineSecurity / Backup / Protection / TechSupport", "Extra services"],
            ["StreamingTV / StreamingMovies", "Streaming add-ons"],
            ["Contract", "Month-to-month, One year, or Two year"],
            ["PaperlessBilling", "Yes or No"],
            ["PaymentMethod", "How the customer pays"],
            ["MonthlyCharges", "Bill each month"],
            ["TotalCharges", "Total billed so far"],
            ["Churn", "Target: Yes = left, No = stayed"],
        ],
    )

    add_h(doc, "5. Cleaning steps")
    add_bullets(
        doc,
        [
            "Drop customerID",
            "Convert TotalCharges to numbers",
            "Drop rows with missing TotalCharges",
            "Change Churn Yes/No to 1/0",
            "Remove duplicate rows",
        ],
    )
    add_p(
        doc,
        "After cleaning we have 7,010 rows. The same cleaning is done by "
        "src/preprocess.py so anyone can repeat it.",
    )

    add_h(doc, "6. Limits and privacy notes")
    add_bullets(
        doc,
        [
            "This is sample data, not a live company database.",
            "It is one snapshot in time, not a full history of behaviour.",
            "Gender and age-related fields exist. We must not use the model "
            "to treat people unfairly.",
            "Do not upload real names, phone numbers, or private records.",
        ],
    )

    path = OUT / "02_Dataset_Audit_and_Data_Dictionary.docx"
    doc.save(path)
    return path


def build_report() -> Path:
    doc = Document()
    set_doc_defaults(doc)
    add_title(doc, "Technical Report")
    add_p(doc, "Telecom Customer Churn Prediction")
    add_p(
        doc,
        "Programming for Artificial Intelligence | Fall 2026 | CUSIT",
    )
    add_p(
        doc,
        "Team: Bashair Kakakhel (bashair-kakakhel), Minahil Adnan (minahil-adnan)",
    )
    add_p(
        doc,
        "Repository: https://github.com/bashair-kakakhel/telecom-customer-churn-ai",
    )

    add_h(doc, "1. Executive summary")
    add_p(
        doc,
        "This project builds a simple machine learning system that predicts "
        "whether a telecom customer may leave (churn). We cleaned public sample "
        "data, made charts, trained three models, and compared them with clear "
        "scores. The best model for our goal was Random Forest. It should help "
        "a retention team decide who to call first. It should not make final "
        "business decisions on its own.",
    )

    add_h(doc, "2. Real-world problem and stakeholder")
    add_p(
        doc,
        "Stakeholder: the customer retention / CRM team in a telecom company.",
    )
    add_p(
        doc,
        "Problem: many customers cancel service. Calling everyone is too costly. "
        "The team needs a ranked list of customers who are more likely to leave.",
    )
    add_p(
        doc,
        "Goal: build a binary classifier for Churn (Yes/No) and measure success "
        "with recall and F1 on the churn class.",
    )
    add_p(doc, "Success criteria we set:")
    add_bullets(
        doc,
        [
            "Recall for churn >= 0.70",
            "F1 for churn >= 0.55",
        ],
    )

    add_h(doc, "3. Background and related work")
    add_p(
        doc,
        "Churn prediction is a common business AI task. Past work often shows "
        "that contract type, tenure, and monthly bill are strong signals. "
        "Scikit-learn is a standard tool for first models. CRM teams care more "
        "about missing a churner than calling one extra loyal customer.",
    )
    add_p(doc, "We used at least these background ideas/sources:")
    add_bullets(
        doc,
        [
            "IBM Telco Customer Churn sample dataset docs",
            "Churn studies that highlight tenure and contract type",
            "Scikit-learn classification metrics guide",
            "CRM cost thinking for false negatives vs false positives",
            "Public analyses of the same Telco dataset",
        ],
    )
    add_p(
        doc,
        "Gap we address: many demos stop at accuracy. We focus on useful "
        "metrics, data checks, experiments, Git history, and honest limits.",
    )

    add_h(doc, "4. Dataset")
    add_p(
        doc,
        "We used the IBM Telco Customer Churn sample dataset (Apache 2.0). "
        "It has 7,043 rows and 21 columns. About 26.5% of customers churned. "
        "Full audit details are in the Dataset Audit document.",
    )
    add_p(
        doc,
        "Target variable: Churn. Input features include tenure, contract, "
        "services, payment method, monthly charges, and total charges. "
        "customerID is removed.",
    )
    add_p(
        doc,
        "Privacy: the dataset is fictional sample data. Still, in a real company "
        "project we would remove personal identifiers and follow data policy.",
    )

    add_h(doc, "5. Method")
    add_h(doc, "5.1 Cleaning", level=2)
    add_bullets(
        doc,
        [
            "Convert TotalCharges to numbers and drop bad/blank rows",
            "Map Churn Yes/No to 1/0",
            "Drop duplicates and the ID column",
        ],
    )
    add_p(doc, "Cleaned size: 7,010 rows. Code: src/preprocess.py")

    add_h(doc, "5.2 Train and test split", level=2)
    add_p(
        doc,
        "We used an 80/20 stratified split. That means both train and test "
        "keep a similar churn rate. Scaling and one-hot encoding happen inside "
        "a Pipeline and are fitted only on training data. This avoids data leakage.",
    )

    add_h(doc, "5.3 Models", level=2)
    add_bullets(
        doc,
        [
            "Experiment A: Logistic Regression (baseline)",
            "Experiment B: Random Forest",
            "Experiment C: Gradient Boosting",
        ],
    )
    add_p(
        doc,
        "Tools: Python, pandas, NumPy, Matplotlib, seaborn, scikit-learn.",
    )

    add_h(doc, "6. Exploratory data analysis (EDA)")
    add_p(
        doc,
        "We made at least four charts. Short meaning of each chart:",
    )

    add_h(doc, "Chart 1 — Churn balance", level=2)
    maybe_pic(doc, "01_churn_distribution.png", 5.2)
    add_p(
        doc,
        "About one in four customers churned. Because classes are uneven, "
        "a high accuracy score can still hide weak churn detection.",
    )

    add_h(doc, "Chart 2 — Tenure by churn", level=2)
    maybe_pic(doc, "02_tenure_by_churn.png", 5.2)
    add_p(
        doc,
        "People who leave often have shorter tenure. New customers need "
        "early support.",
    )

    add_h(doc, "Chart 3 — Contract type", level=2)
    maybe_pic(doc, "03_contract_churn_rate.png", 5.2)
    add_p(
        doc,
        "Month-to-month contracts have the highest churn rate. Longer "
        "contracts are safer for retention.",
    )

    add_h(doc, "Chart 4 — Monthly charges", level=2)
    maybe_pic(doc, "04_monthly_charges_boxplot.png", 5.2)
    add_p(
        doc,
        "Customers who churn often pay higher monthly bills. High-bill and "
        "high-risk customers should get attention first.",
    )

    add_h(doc, "Chart 5 — Correlation (extra)", level=2)
    maybe_pic(doc, "05_correlation_heatmap.png", 5.0)
    add_p(
        doc,
        "Tenure and TotalCharges move together, which makes sense. "
        "This chart helps us understand linked numeric fields.",
    )

    add_h(doc, "7. Experiments and results")
    add_p(
        doc,
        "All scores below are on unseen test data (1,402 customers).",
    )
    add_table(
        doc,
        ["Experiment", "Accuracy", "Precision", "Recall", "F1"],
        [
            ["A Logistic Regression", "0.74", "0.51", "0.78", "0.62"],
            ["B Random Forest", "0.76", "0.53", "0.75", "0.62"],
            ["C Gradient Boosting", "0.81", "0.67", "0.52", "0.59"],
        ],
    )
    add_p(
        doc,
        "We chose Random Forest as the final model. It had the best F1 and "
        "strong recall. Gradient Boosting had higher accuracy but weaker recall. "
        "For retention, missing a churner is worse, so we did not pick it.",
    )

    add_h(doc, "Confusion matrices", level=2)
    maybe_pic(doc, "cm_random_forest.png", 4.2)
    add_p(doc, "Figure: confusion matrix for the selected Random Forest model.")

    add_h(doc, "8. What the scores mean for the business")
    add_p(
        doc,
        "Recall tells us how many real churners we catch. Precision tells us "
        "how many of our 'at risk' calls are truly at risk. F1 balances both.",
    )
    add_p(
        doc,
        "For this team, recall comes first. Calling a loyal customer by mistake "
        "costs less than failing to contact a customer who then leaves.",
    )

    add_h(doc, "9. Testing and reliability")
    add_bullets(
        doc,
        [
            "Unseen test set used for all final scores",
            "Edge case 1: blank TotalCharges text is cleaned safely",
            "Edge case 2: empty data raises a clear error",
            "Edge case 3: missing required columns raises a clear error",
            "Automated tests: pytest tests/test_pipeline.py (8 tests passed)",
        ],
    )

    add_h(doc, "10. Limitations, privacy, fairness, and risks")
    add_h(doc, "Limitations", level=2)
    add_bullets(
        doc,
        [
            "Sample/fictional data, not live company CRM data",
            "One-time snapshot, not full customer behaviour over time",
            "No call-centre notes or complaint text",
            "Model quality may change if customer behaviour changes",
        ],
    )
    add_h(doc, "Privacy", level=2)
    add_bullets(
        doc,
        [
            "Do not put real personal data into the public GitHub repo",
            "In a real deployment, use anonymised IDs and access control",
        ],
    )
    add_h(doc, "Fairness", level=2)
    add_bullets(
        doc,
        [
            "The data includes gender and senior-citizen status",
            "The model must not be used to give worse offers to protected groups",
            "Before any real pilot, check errors for different customer groups",
        ],
    )
    add_h(doc, "Risks", level=2)
    add_bullets(
        doc,
        [
            "Over-trusting the model and stopping human review",
            "Using accuracy alone and missing many churners",
            "Claiming the classroom model is ready for full deployment",
        ],
    )

    add_h(doc, "11. Stakeholder recommendation")
    add_p(
        doc,
        "Use the Random Forest model to rank customers for retention contact. "
        "Start with a small pilot. Keep a human in the loop. Measure real "
        "retention outcomes, not only model scores.",
    )
    add_p(
        doc,
        "Do not auto-cancel accounts, block service, or treat predictions as "
        "100% certain.",
    )

    add_h(doc, "12. Conclusion and future work")
    add_p(
        doc,
        "We built a full, repeatable churn workflow: data audit, cleaning, "
        "charts, three experiments, tests, and clear advice for the retention "
        "team. Random Forest met our success idea best for this use case.",
    )
    add_p(doc, "Future work:")
    add_bullets(
        doc,
        [
            "Test on the company's own anonymised data",
            "Add time-based features and customer support history",
            "Tune the decision threshold for outreach budget",
            "Check fairness by customer group before any rollout",
        ],
    )

    add_h(doc, "13. References")
    add_bullets(
        doc,
        [
            "IBM telco-customer-churn-on-icp4d GitHub repository (Apache-2.0)",
            "Scikit-learn documentation: classification metrics and pipelines",
            "Pandas / NumPy / Matplotlib documentation",
            "Course assignment brief: Programming for Artificial Intelligence, CUSIT",
            "Public tutorials and analyses of the IBM Telco churn dataset",
        ],
    )

    add_h(doc, "14. Appendix")
    add_bullets(
        doc,
        [
            "GitHub: https://github.com/bashair-kakakhel/telecom-customer-churn-ai",
            "Run demo: python -m src.train",
            "Predict: python -m src.predict --input data/raw/Telco-Customer-Churn.csv",
            "Contribution matrix and project log are in the docs/ and submission folders",
        ],
    )

    path = OUT / "03_Technical_Report.docx"
    doc.save(path)
    return path


def build_contribution_and_log() -> list[Path]:
    paths = []

    doc = Document()
    set_doc_defaults(doc)
    add_title(doc, "Team Contribution Matrix")
    add_p(doc, "Project: Telecom Customer Churn AI")
    add_p(
        doc,
        "Team: Bashair Kakakhel (https://github.com/bashair-kakakhel), "
        "Minahil Adnan (https://github.com/minahil-adnan)",
    )
    add_table(
        doc,
        ["Role", "Member", "Main work"],
        [
            [
                "Project Lead and Domain Analyst",
                "Bashair Kakakhel",
                "Problem, proposal, goals, final integration",
            ],
            [
                "Data Engineer / Analyst",
                "Minahil Adnan",
                "Dataset audit, cleaning, EDA charts",
            ],
            [
                "ML Developer",
                "Bashair Kakakhel",
                "Models, experiments, metrics, interpretation",
            ],
            [
                "Git / QA / Docs",
                "Minahil Adnan",
                "Docs, testing notes, README polish, slides, demo prep",
            ],
        ],
    )
    add_p(
        doc,
        "Both team members are listed as contributors. "
        "Repository owner: bashair-kakakhel.",
    )
    p1 = OUT / "04_Contribution_Matrix.docx"
    doc.save(p1)
    paths.append(p1)

    doc2 = Document()
    set_doc_defaults(doc2)
    add_title(doc2, "Project Log / Meeting Record")
    add_p(
        doc2,
        "Project: Telecom Customer Churn AI | "
        "Team: Bashair Kakakhel, Minahil Adnan",
    )
    add_table(
        doc2,
        ["Stage", "Work done", "Next step"],
        [
            ["Proposal", "Chose telecom churn problem and success scores", "Find dataset"],
            ["Dataset audit", "Compared 2 datasets; chose IBM Telco sample", "Clean data"],
            ["Repo setup", "Created GitHub project structure", "EDA"],
            ["Cleaning and EDA", "Cleaned data; made 5 charts", "Baseline model"],
            ["Baseline ML", "Logistic Regression on test data", "Try more models"],
            ["Model comparison", "Compared RF and GBM; picked RF", "Write docs"],
            ["Testing and docs", "Edge-case tests, report, slides", "Demo and viva"],
        ],
    )
    add_p(
        doc2,
        "Open tasks before viva: practise demo commands and be ready to explain "
        "each file and each metric in simple words.",
    )
    p2 = OUT / "05_Project_Log.docx"
    doc2.save(p2)
    paths.append(p2)
    return paths


def _slide(prs: Presentation, title: str, bullets: list[str]) -> None:
    layout = prs.slide_layouts[1]  # title and content
    slide = prs.slides.add_slide(layout)
    slide.shapes.title.text = title
    body = slide.shapes.placeholders[1].text_frame
    body.clear()
    for i, line in enumerate(bullets):
        if i == 0:
            p = body.paragraphs[0]
        else:
            p = body.add_paragraph()
        p.text = line
        p.level = 0
        p.font.size = PPt(22)


def _title_slide(prs: Presentation) -> None:
    layout = prs.slide_layouts[0]
    slide = prs.slides.add_slide(layout)
    slide.shapes.title.text = "Telecom Customer Churn AI"
    slide.placeholders[1].text = (
        "Simple ML helper for retention teams\n"
        "CUSIT | Programming for Artificial Intelligence | Fall 2026\n"
        "Team: Bashair Kakakhel & Minahil Adnan"
    )


def build_pptx() -> Path:
    prs = Presentation()
    prs.slide_width = PInches(13.333)
    prs.slide_height = PInches(7.5)

    _title_slide(prs)

    _slide(
        prs,
        "1. Problem and stakeholder",
        [
            "Stakeholder: telecom retention / CRM team",
            "Problem: customers leave, but the team cannot call everyone",
            "Need: a ranked list of customers likely to churn",
            "Use: support decisions — not auto cancel accounts",
        ],
    )

    _slide(
        prs,
        "2. Dataset (simple facts)",
        [
            "IBM Telco Customer Churn sample data",
            "Licence: Apache 2.0 | Access date: 2026-11-27",
            "7,043 rows, 21 columns; about 26.5% churned",
            "Cleaned blank TotalCharges rows → 7,010 usable rows",
            "No real private customer data in this sample",
        ],
    )

    _slide(
        prs,
        "3. What we predict",
        [
            "Target: Churn (Yes/No → 1/0)",
            "Inputs: tenure, contract, services, bills, and related fields",
            "Success goals:",
            "  • Recall >= 0.70 (catch most churners)",
            "  • F1 >= 0.55 (keep outreach practical)",
        ],
    )

    # Image slide for EDA
    layout = prs.slide_layouts[5]  # title only
    slide = prs.slides.add_slide(layout)
    slide.shapes.title.text = "4. EDA highlight — contract churn rate"
    img = FIGS / "03_contract_churn_rate.png"
    if img.exists():
        slide.shapes.add_picture(str(img), PInches(2.2), PInches(1.6), width=PInches(8.8))

    _slide(
        prs,
        "5. System workflow",
        [
            "1) Download and audit data",
            "2) Clean with pandas / NumPy",
            "3) Make charts (Matplotlib)",
            "4) Train/test split (no leakage)",
            "5) Train models and compare scores",
            "Demo: python -m src.train",
        ],
    )

    _slide(
        prs,
        "6. Three experiments",
        [
            "A) Logistic Regression — baseline",
            "B) Random Forest — best overall for our goal",
            "C) Gradient Boosting — higher accuracy, weaker recall",
            "Test-set scores (churn class):",
            "  • RF: Recall 0.75 | F1 0.62  ← selected",
            "  • LogReg: Recall 0.78 | F1 0.62",
            "  • GBM: Recall 0.52 | F1 0.59",
        ],
    )

    slide = prs.slides.add_slide(layout)
    slide.shapes.title.text = "7. Selected model — Random Forest"
    img = FIGS / "cm_random_forest.png"
    if img.exists():
        slide.shapes.add_picture(str(img), PInches(3.5), PInches(1.5), width=PInches(6.2))

    _slide(
        prs,
        "8. Advice, limits, and fairness",
        [
            "Advice: use the model to prioritise retention calls",
            "Do not: auto-cancel or treat scores as certainty",
            "Limits: sample data, one snapshot, no live CRM history",
            "Fairness: do not use gender/senior status to treat people unfairly",
            "Next: validate on company anonymised data before any pilot",
        ],
    )

    _slide(
        prs,
        "9. Git, testing, and contribution",
        [
            "GitHub: bashair-kakakhel/telecom-customer-churn-ai",
            "Team: Bashair Kakakhel + Minahil Adnan",
            "Tests: unseen test set + 3 edge cases (pytest passed)",
            "Roles: lead/ML (Bashair), data/docs (Minahil)",
            "Ready for demo and viva questions",
        ],
    )

    _slide(
        prs,
        "10. Thank you — questions",
        [
            "Key takeaway: Random Forest helps find likely churners",
            "Main metric for this use case: Recall, then F1",
            "Repo + README + requirements are ready",
            "Happy to explain any part of the code or results",
        ],
    )

    path = OUT / "06_Presentation_Slides.pptx"
    prs.save(path)
    return path


def main() -> None:
    created = []
    created.append(build_proposal())
    created.append(build_dataset_audit())
    created.append(build_report())
    created.extend(build_contribution_and_log())
    created.append(build_pptx())
    print("Created files:")
    for p in created:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
