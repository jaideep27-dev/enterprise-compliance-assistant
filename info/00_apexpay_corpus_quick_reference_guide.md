# ApexPay Compliance Corpus — Quick-Reference Guide

This guide gives a plain-English summary of every document in your `data/raw/` folder so you can quickly understand what each file does and how they interact in your RAG system.

---

## 1. Vendor Contracts (`contracts/`)
*These are the original base agreements signed with each third-party vendor.*

* **`cloudhost_msa_2024.pdf` (`DOC-MSA-001`) — Cloud Infrastructure (Tier-1)**
  * **What it is:** ApexPay's base cloud hosting contract (Mumbai & Hyderabad servers).
  * **Key terms:** ₹20L/year, 99.90% uptime, **72-hour** breach notification, RBI audit rights, and 1x liability cap (₹20L).
  * **Why it matters:** Partially outdated—later overridden by the 2026 Amendment.

* **`verifykyc_msa_2024.pdf` (`DOC-MSA-002`) — Identity & KYC Verification (Tier-1)**
  * **What it is:** Contract for PAN/Aadhaar verification and Video KYC APIs.
  * **Key terms:** ₹18L/year, 24-hour breach notification, India data residency, and **passive sub-processor approval** (VerifyKYC can add sub-contractors after 30 days if ApexPay doesn't object).
  * **Why it matters:** The sub-processor rule is later tightened by the 2026 Amendment.

* **`payswitch_msa_2025.pdf` (`DOC-MSA-003`) — Payment Switching & Settlement (Tier-1)**
  * **What it is:** Core UPI/card payment rail contract.
  * **Key terms:** ₹35L/year, **12-hour** breach notification, **99.50%** uptime, PCI-DSS v4.0 Level 1 certified, India localization, and 2x liability cap (₹70L).
  * **Why it matters:** The uptime SLA and penalties are later upgraded by the 2026 Amendment.

* **`mailpulse_msa_2025.pdf` (`DOC-MSA-004`) — Email Relay SaaS (Tier-2)**
  * **What it is:** Low-cost SaaS tool for generic marketing newsletters (not supposed to touch customer PII).
  * **Key terms:** ₹8L/year, 48-hour breach notice, stores email logs in **US-East**, and **explicitly denies right-to-audit**.
  * **Why it matters:** Planted compliance trap—if anyone uses MailPulse for customer receipts/PII, it violates ApexPay's Privacy Policy and RBI rules.

---

## 2. Contract Amendments (`amendments/`)
*Official updates signed in 2026 that override specific clauses in the base contracts above.*

* **`cloudhost_amendment_1_2026.pdf` (`DOC-AMD-001`)**
  * **Overrides:** `DOC-MSA-001` (Sections 2.1, 4.2, 6.1).
  * **What changed:** Tightens breach notification from **72 hours → 24 hours** (4 hours for active exfiltration) and increases the annual fee from **₹20L → ₹40L/year** (pushing it into CISO + CFO approval territory).

* **`verifykyc_amendment_1_2026.pdf` (`DOC-AMD-002`)**
  * **Overrides:** `DOC-MSA-002` (Section 6.1).
  * **What changed:** Revokes 30-day passive sub-processor approval. VerifyKYC now needs **explicit prior written consent** from ApexPay's CISO and Legal (45-day review) before onboarding any sub-processor.

* **`payswitch_amendment_1_2026.pdf` (`DOC-AMD-003`)**
  * **Overrides:** `DOC-MSA-003` (Schedule A).
  * **What changed:** Raises monthly uptime guarantee from **99.50% → 99.95%**, increases service credit penalties to **10%–30%**, and lets ApexPay terminate for cause after 3 SLA failures in 12 months.

---

## 3. Internal Policies (`policies/`)
*ApexPay's own mandatory security, privacy, and incident-response rulebooks.*

* **`apexpay_infosec_policy_v2.pdf` (`DOC-POL-001`) — Third-Party InfoSec Policy**
  * **What it sets:** Minimum security bar for vendors. Tier-1 vendors *must* have **≤ 24-hour** breach notice, AES-256 encryption, TLS 1.3, SOC 2 Type II, and mandatory RBI/ApexPay audit rights.

* **`apexpay_data_privacy_policy.pdf` (`DOC-POL-002`) — Data Privacy & Localization Policy**
  * **What it sets:** Strict **India-only storage** for all Indian customer PII (bans foreign log storage like US-East for PII), 90-day max backup deletion on termination, and a ban on using customer data for AI training.

* **`apexpay_incident_response_policy.pdf` (`DOC-POL-003`) — Cyber Incident Response Policy**
  * **What it sets:** Internal severity levels (Sev-1 to Sev-4) and statutory clocks—ApexPay must notify **RBI & CERT-In within 6 hours** of a critical Sev-1 incident, and the **DPDP Board within 72 hours** of a personal data breach.

---

## 4. Standard Operating Procedures (`sops/`)
*Step-by-step operational playbooks for ApexPay's Procurement, Risk, and IT teams.*

* **`procurement_approval_sop.pdf` (`DOC-SOP-001`) — Contract Approval Authority Matrix**
  * **What it sets:** Who must sign off based on Annual Contract Value (ACV):
    * `≤ ₹10L`: Department Head
    * `₹10L – ₹25L`: VP + Legal Counsel
    * `> ₹25L`: **CISO + CFO**
    * `> ₹1 Crore`: CISO + CFO + CEO
  * **Key rule:** If a renewal or amendment pushes a contract into a higher band (like CloudHost jumping from ₹20L to ₹40L), it must get the higher band's sign-off.

* **`tprm_vendor_onboarding_sop.pdf` (`DOC-SOP-002`) — Vendor Risk & Onboarding SOP**
  * **What it sets:** How vendors are classified as **Tier-1** (touches PII, payments, or core infra) vs. **Tier-2** (no PII). Includes an **automatic re-tiering rule** if a Tier-2 tool starts handling customer PII.

* **`vendor_offboarding_sop.pdf` (`DOC-SOP-003`) — Vendor Offboarding SOP**
  * **What it sets:** Mandatory exit checklist—revoke API keys/IAM access within **24 hours**, collect a signed **Certificate of Data Destruction within 30 days**, and confirm cold-backup purge within **90 days**.

---

## 5. Public Regulatory Frameworks (`regulations/`)
*Real-world laws and industry standards that ApexPay's policies and contracts must satisfy.*

* **`rbi_outsourcing_2025.pdf`** — Reserve Bank of India rules on managing third-party IT/outsourcing risk (right-to-audit, sub-contractor controls, exit strategies, incident reporting).
* **`dpdp_act_2023.pdf`** — India's Digital Personal Data Protection Act (Data Fiduciary vs. Data Processor contracts, security safeguards, breach reporting, data erasure).
* **`pci_dss_v4_quick_ref.pdf`** — Payment Card Industry security standard for protecting cardholder data (encryption, network segmentation, access control).

---

## Quick Cheat Sheet: How They Connect
* **CloudHost (2024 vs 2026):** `DOC-MSA-001` (72-hr, ₹20L) → overridden by `DOC-AMD-001` (24-hr, ₹40L) → now passes `DOC-POL-001` (≤ 24-hr) and requires **CISO + CFO** sign-off per `DOC-SOP-001` (> ₹25L).
* **MailPulse Compliance Risk:** `DOC-MSA-004` (US-East logs, no audit rights) is fine *only* as Tier-2 non-PII; if used for customer emails, it violates `DOC-POL-002` (India localization), `DOC-SOP-002` (auto re-tiering), and `DOC-POL-001` (audit rights).
* **VerifyKYC Sub-Processors:** `DOC-MSA-002` (passive 30-day notice) → overridden by `DOC-AMD-002` (explicit prior written consent) to align with `DOC-SOP-002` and RBI rules.