"""
ingestion/extractors/metadata_extractor.py
============================================
PURPOSE:
    Auto-detects document metadata from filenames, file paths, and
    content patterns when explicit metadata isn't provided.

    This reduces the manual tagging burden during bulk ingestion.
    You can drop 500 PDFs into a folder and get reasonable metadata
    inferred automatically.

WHAT IT INFERS:
    - Department:        from folder path or filename keywords
    - Sensitivity level: from filename keywords or content patterns
    - Document type:     from filename patterns (SOP, Policy, Circular, etc.)
    - Version:           from "v1.2" or "version 3" patterns in filename
    - Effective date:    from "YYYY-MM-DD" patterns in filename or content
    - Allowed roles:     from department + sensitivity combination
"""

import re
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple


class MetadataExtractor:
    """
    Auto-detects document metadata from filenames and file paths.

    Usage:
        extractor = MetadataExtractor()
        meta = extractor.extract("C:/SharePoint/Compliance/AML_Policy_v2.1_2024-01-15.pdf")
        print(meta["department"])         # "Compliance"
        print(meta["sensitivity_level"])  # "Restricted"
        print(meta["document_type"])      # "policy"
        print(meta["version"])            # "2.1"
    """

    # Department keyword → role mapping
    DEPT_KEYWORDS = {
        "compliance":   ("Compliance",   ["Compliance", "Risk", "Management", "Admin"]),
        "aml":          ("AML",          ["AML", "Compliance", "Management", "Admin"]),
        "risk":         ("Risk",         ["Risk", "Management", "Admin"]),
        "hr":           ("HR",           ["HR", "Management", "Admin"]),
        "operations":   ("Operations",   ["L1_Operations", "L2_Operations", "Management", "Admin"]),
        "ops":          ("Operations",   ["L1_Operations", "L2_Operations", "Management", "Admin"]),
        "management":   ("Management",   ["Management", "Admin"]),
        "treasury":     ("Treasury",     ["Risk", "Management", "Admin"]),
        "credit":       ("Credit",       ["Risk", "Management", "Admin"]),
        "audit":        ("Audit",        ["Compliance", "Management", "Admin"]),
        "legal":        ("Legal",        ["Compliance", "Management", "Admin"]),
    }

    # Sensitivity keyword patterns
    SENSITIVITY_PATTERNS = {
        "Confidential": [
            r"confidential", r"board[-_\s]decision", r"m&a", r"merger",
            r"acquisition", r"sar", r"suspicious[-_\s]activity",
        ],
        "Restricted": [
            r"restricted", r"aml[-_\s]policy", r"risk[-_\s]appetite",
            r"exception[-_\s]threshold", r"regulatory[-_\s]finding",
            r"escalation[-_\s]limit",
        ],
        "Internal": [
            r"internal", r"sop", r"procedure", r"guideline", r"policy",
            r"circular", r"directive",
        ],
    }

    # Document type patterns
    DOCTYPE_PATTERNS = {
        "policy":        [r"policy", r"pol[-_]"],
        "sop":           [r"sop", r"standard[-_\s]operating[-_\s]procedure"],
        "circular":      [r"circular", r"cir[-_]"],
        "directive":     [r"directive", r"dir[-_]"],
        "guideline":     [r"guideline", r"guide"],
        "threshold":     [r"threshold", r"limit", r"matrix"],
        "report":        [r"report", r"rpt[-_]"],
        "email":         [r"\.eml$", r"\.msg$"],
        "procedure":     [r"procedure", r"proc[-_]"],
    }

    def extract(self, file_path: str) -> dict:
        """
        Extracts metadata from a file path.

        Returns a dict with keys matching IngestionRequest fields:
        {
            department, sensitivity_level, allowed_roles,
            document_type, version, effective_date, title
        }
        """
        path      = Path(file_path)
        full_path = str(path).lower()
        stem      = path.stem.lower()

        # Title: clean filename
        title = path.stem.replace("_", " ").replace("-", " ").title()

        # Department + allowed roles
        department, allowed_roles = self._detect_department(full_path)

        # Sensitivity level
        sensitivity = self._detect_sensitivity(full_path)

        # Adjust allowed roles based on sensitivity
        if sensitivity == "Confidential" and "L1_Operations" in allowed_roles:
            allowed_roles = [r for r in allowed_roles if r not in ("L1_Operations", "L2_Operations")]

        # Document type
        doc_type = self._detect_doc_type(stem)

        # Version
        version = self._detect_version(stem) or "1.0"

        # Effective date
        effective_date = self._detect_date(stem)

        return {
            "title":             title,
            "department":        department,
            "sensitivity_level": sensitivity,
            "allowed_roles":     allowed_roles,
            "document_type":     doc_type,
            "version":           version,
            "effective_date":    effective_date,
        }

    def _detect_department(self, path: str) -> Tuple[Optional[str], List[str]]:
        """Detects department from path keywords."""
        for keyword, (dept, roles) in self.DEPT_KEYWORDS.items():
            if keyword in path:
                return dept, roles
        return None, ["L1_Operations", "Management", "Admin"]

    def _detect_sensitivity(self, path: str) -> str:
        """Detects sensitivity level from path/filename keywords."""
        for level, patterns in self.SENSITIVITY_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, path, re.IGNORECASE):
                    return level
        return "Internal"

    def _detect_doc_type(self, stem: str) -> str:
        """Detects document type from filename patterns."""
        for doc_type, patterns in self.DOCTYPE_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, stem, re.IGNORECASE):
                    return doc_type
        return "policy"

    def _detect_version(self, stem: str) -> Optional[str]:
        """Extracts version number from filename (e.g., v2.1, version_3)."""
        patterns = [
            r"v(\d+\.\d+)",         # v2.1
            r"v(\d+)",              # v3
            r"version[-_\s](\d+)",  # version_3
            r"rev[-_\s]?(\d+)",     # rev2
        ]
        for pattern in patterns:
            match = re.search(pattern, stem, re.IGNORECASE)
            if match:
                return match.group(1)
        return None

    def _detect_date(self, stem: str) -> Optional[str]:
        """Extracts date from filename (e.g., 2024-01-15, 20240115)."""
        patterns = [
            r"(\d{4}-\d{2}-\d{2})",     # 2024-01-15
            r"(\d{4}_\d{2}_\d{2})",     # 2024_01_15
            r"(\d{8})",                  # 20240115
        ]
        for pattern in patterns:
            match = re.search(pattern, stem)
            if match:
                raw = match.group(1).replace("_", "-")
                if len(raw) == 8:
                    raw = f"{raw[:4]}-{raw[4:6]}-{raw[6:]}"
                try:
                    datetime.strptime(raw, "%Y-%m-%d")
                    return raw
                except ValueError:
                    continue
        return None