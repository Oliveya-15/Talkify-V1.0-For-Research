"""Builds data/metadata/documents.csv -- provenance record for every PDF in
data/documents/. All 14 documents are real, publicly available files; the
"source_repo" column records the open-source test-fixture corpus they were
obtained from (each of these corpora bundles real-world documents, not
synthetic ones, precisely so that PDF-processing libraries can be tested
against realistic layouts). Direct government/publisher URLs are given
where they could be confirmed; otherwise the GitHub path is the citable
source. See README.md for the full reproducibility note.
"""
import csv

ROWS = [
    dict(id="doc01", filename="doc01_warn_report.pdf",
         title="WARN Report: Summary by Received Date, 07/01/2015-03/25/2016",
         doc_type="Government report (labor)", pages=16, language="en",
         origin="California Employment Development Department (WARN Act notices)",
         source_repo="jsvine/pdfplumber, tests/pdfs/WARN-Report-for-7-1-2015-to-03-25-2016.pdf"),
    dict(id="doc02", filename="doc02_federal_register.pdf",
         title="Federal Register Vol. 85, No. 152 -- Proposed Rules (FAA Airworthiness Directives)",
         doc_type="Government regulatory notice", pages=15, language="en",
         origin="U.S. Federal Register / Government Publishing Office (public domain, 17 U.S.C. 105)",
         source_repo="jsvine/pdfplumber, tests/pdfs/federal-register-2020-17221.pdf"),
    dict(id="doc03", filename="doc03_diesel_engine_rules.pdf",
         title="Rules for Classification: Pt C, Ch 1, Sec 2 -- Diesel Engines (Jan 2020)",
         doc_type="Technical/engineering standard", pages=23, language="en",
         origin="Bureau Veritas Marine & Offshore classification rules",
         source_repo="camelot-dev/camelot, tests/files/diesel_engines.pdf"),
    dict(id="doc04", filename="doc04_layoutparser_paper.pdf",
         title="LayoutParser: A Unified Toolkit for Deep Learning Based Document Image Analysis",
         doc_type="Academic paper", pages=16, language="en",
         origin="Shen et al., arXiv:2103.15348 (ICDAR 2021 / ECCV workshop)",
         source_repo="Unstructured-IO/unstructured, example-docs/pdf/layout-parser-paper.pdf"),
    dict(id="doc05", filename="doc05_dpr_paper.pdf",
         title="Dense Passage Retrieval for Open-Domain Question Answering",
         doc_type="Academic paper", pages=13, language="en",
         origin="Karpukhin et al., EMNLP 2020, arXiv:2004.04906",
         source_repo="Unstructured-IO/unstructured, example-docs/pdf/multi-column.pdf"),
    dict(id="doc07", filename="doc07_cython_docs.pdf",
         title="Cython Reference Guide, Release 0.29a0",
         doc_type="Open-source software documentation", pages=11, language="en",
         origin="Cython project (Behnel, Bradshaw, Stein, Furnish, Seljebotn, Ewing, Gellner)",
         source_repo="pymupdf/PyMuPDF, tests/resources/cython.pdf"),
    dict(id="doc08", filename="doc08_chelsea_transport_plan_fr.pdf",
         title="Plan directeur de transport actif de la municipalite de Chelsea -- Rapport final (Jan 2021)",
         doc_type="Municipal government report (French)", pages=65, language="fr",
         origin="Municipalite de Chelsea, Quebec",
         source_repo="jsvine/pdfplumber, tests/pdfs/chelsea_pdta.pdf"),
    dict(id="doc09", filename="doc09_reliance_annual_report.pdf",
         title="Reliance Industries Limited -- Integrated Annual Report 2021-22 (excerpt)",
         doc_type="Corporate annual report", pages=3, language="en",
         origin="Reliance Industries Limited public investor-relations disclosure",
         source_repo="Unstructured-IO/unstructured, example-docs/pdf/reliance.pdf"),
    dict(id="doc10", filename="doc10_creativity_ml_paper.pdf",
         title="Creativity in Machine Learning",
         doc_type="Academic paper", pages=8, language="en",
         origin="Martin Thoma",
         source_repo="jsvine/pdfplumber, tests/pdfs/issue-982-example.pdf"),
    dict(id="doc11", filename="doc11_jal_traffic_report.pdf",
         title="JAL Group Traffic and Flight Operation Data, December 2015",
         doc_type="Corporate operational data report", pages=5, language="en",
         origin="Japan Airlines (JAL) Group public investor-relations traffic statistics",
         source_repo="jsvine/pdfplumber, tests/pdfs/issue-53-example.pdf"),
    dict(id="doc12", filename="doc12_energy_tariff.pdf",
         title="Good Energy SVT -- Tariff Information Label",
         doc_type="Utility tariff disclosure", pages=2, language="en",
         origin="Good Energy (UK electricity/gas supplier), effective 01/04/2025",
         source_repo="camelot-dev/camelot, tests/files/good_energy.pdf"),
    dict(id="doc13", filename="doc13_training_module.pdf",
         title="Product Development and Quality Assurance -- Course Module Outline",
         doc_type="Training / course material", pages=2, language="en",
         origin="Generic corporate training-course outline",
         source_repo="Unstructured-IO/unstructured, example-docs/pdf/list-item-example.pdf"),
    dict(id="doc14", filename="doc14_demolition_committee_minutes_fr.pdf",
         title="Comite de demolition -- Proces-verbal, seance du 20 juin 2023",
         doc_type="Municipal government meeting minutes (French)", pages=2, language="fr",
         origin="Ville de Sainte-Adele, Quebec",
         source_repo="jsvine/pdfplumber, tests/pdfs/2023-06-20-PV.pdf"),
    dict(id="doc15", filename="doc15_home_loan_rates.pdf",
         title="Home Loan Interest Rates, effective 9 April 2019",
         doc_type="Financial/banking disclosure", pages=2, language="en",
         origin="Commonwealth Bank of Australia public rate sheet",
         source_repo="jsvine/pdfplumber, tests/pdfs/pr-138-example.pdf"),
]

if __name__ == "__main__":
    with open("data/metadata/documents.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(ROWS[0].keys()))
        writer.writeheader()
        writer.writerows(ROWS)
    total_pages = sum(r["pages"] for r in ROWS)
    print(f"Wrote {len(ROWS)} document records, {total_pages} total pages -> data/metadata/documents.csv")
