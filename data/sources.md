# Law sources

All files were downloaded from the Punjab Code website of the Government of Punjab
(punjabcode.punjab.gov.pk), which publishes both federal laws in force in Punjab and Punjab's own laws.
The federal site pakistancode.gov.pk was not reachable while this project was being built.

| Law | Year | Province | Source |
|---|---|---|---|
| Pakistan Penal Code | 1860 | Federal | https://punjabcode.punjab.gov.pk/en/show_article/U2pQZgYwVWw- |
| Contract Act | 1872 | Federal | https://punjabcode.punjab.gov.pk/en/show_article/ATddaQY5V2E- |
| Specific Relief Act | 1877 | Federal | https://punjabcode.punjab.gov.pk/en/show_article/BjBUYQcxUGA- |
| Transfer of Property Act | 1882 | Federal | https://punjabcode.punjab.gov.pk/en/show_article/U2UANQYwBTA- |
| Muslim Family Laws Ordinance | 1961 | Federal | https://punjabcode.punjab.gov.pk/en/show_article/UGVRZQs.ATQ- |
| Payment of Wages Act | 1936 | Punjab | https://punjabcode.punjab.gov.pk/en/show_article/VmAHM1dkAjM- |
| Family Courts Act | 1964 | Punjab | https://punjabcode.punjab.gov.pk/en/show_article/VmMHMwU0ADM- |
| Punjab Consumer Protection Act | 2005 | Punjab | https://punjabcode.punjab.gov.pk/en/show_article/BjMGMgc2W2M- |
| Punjab Rented Premises Act | 2009 | Punjab | https://punjabcode.punjab.gov.pk/en/show_article/U2YFMVdgAjs- |
| Protection against Harassment of Women at the Workplace Act | 2010 | Punjab | https://punjabcode.punjab.gov.pk/en/show_article/VWACNgA0V2Q- |
| Punjab Protection of Women against Violence Act | 2016 | Punjab | https://punjabcode.punjab.gov.pk/en/show_article/BDECNVFkU2U- |

## Downloaded but not used

- **Guardians and Wards Act 1890** (`raw_laws/guardians_and_wards_act_1890.pdf`): the file is a scan of the
  1890 gazette with no text layer, so pdfplumber cannot read it. It was left out rather than added with
  OCR mistakes in the section text.

## Notes

- Repealed and omitted sections are removed when the text is cut into sections.
- The Penal Code has two different sections numbered 489-F (prize bonds, and dishonest cheques). Both are
  kept; the second is stored as `ppc_1860:489-F#2` and is shown as section 489-F.
