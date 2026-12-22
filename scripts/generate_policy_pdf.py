"""Generate a realistic PDF policy manual in `data/corpus/` using fpdf2."""

from pathlib import Path

from fpdf import FPDF


def generate_pdf(output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "Enterprise Incident Severity & SLA Policy", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    pdf.ln(3)
    pdf.multi_cell(
        0,
        7,
        "Document ID: POL-SRE-009 | Effective Date: 2026-07-01 | Owner: VP of Platform Engineering\n"
        "This policy defines mandatory response times, escalation paths, and postmortem deadlines "
        "for all Tier-0 and Tier-1 production services across the enterprise.",
    )
    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "1. Severity Definitions and Response SLAs", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    rows = [
        "SEV-1 (Critical Outage): Complete outage or >10% customer traffic failing. Acknowledge within 5 minutes, "
        "establish incident bridge within 10 minutes, send executive status updates every 30 minutes, "
        "and publish blameless postmortem within 48 hours.",
        "SEV-2 (Major Degradation): Elevated latency or partial feature impact affecting 1% to 10% of users. "
        "Acknowledge within 15 minutes, status updates every 60 minutes, postmortem within 5 business days.",
        "SEV-3 (Minor Issue): Non-blocking bug or single-replica warning with redundant failover active. "
        "Acknowledge within 4 business hours; resolve within 5 business days via standard ticket queue.",
    ]
    for row in rows:
        pdf.multi_cell(0, 7, f"- {row}")
        pdf.ln(2)

    pdf.add_page()
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "2. Service Availability SLOs and Error Budgets", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(
        0,
        7,
        "Tier-0 authentication and payment APIs must maintain 99.95% rolling 30-day availability "
        "(maximum monthly error budget of 21.6 minutes downtime). Tier-1 internal developer services "
        "target 99.9% availability (43.2 minutes monthly error budget). "
        "When a service exhausts 100% of its monthly error budget, feature deployments freeze until "
        "reliability action items from the latest postmortem are verified in production.",
    )
    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "3. Escalation Contacts and Data Retention", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(
        0,
        7,
        "Security incidents involving SEC_KEY_COMPROMISE must notify the Chief Information Security Officer "
        "within 15 minutes via the #sec-incident channel. Incident tickets and audit logs are retained "
        "for 365 days in immutable cold storage for compliance audits.",
    )

    pdf.output(str(output_path))


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "data" / "corpus" / "enterprise_sla_and_escalation_policy.pdf"
    generate_pdf(out)
    print(f"Generated {out}")
