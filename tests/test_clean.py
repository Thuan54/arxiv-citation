import unittest

try:
    from ..src.m3_matching.clean import (
        clean_arxiv_id,
        clean_authors,
        clean_doi,
        clean_title,
        clean_venue,
        preprocess_bibtex_entry,
        preprocess_reference,
        year_from_arxiv_id,
    )
except ImportError:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    
    from src.m3_matching.clean import (
        clean_arxiv_id,
        clean_authors,
        clean_doi,
        clean_title,
        clean_venue,
        preprocess_bibtex_entry,
        preprocess_reference,
        year_from_arxiv_id,
    )

class TestMilestone3Clean(unittest.TestCase):
    def test_nordic_particles_and_latex_accents(self):
        res = clean_authors([
            "Henrik Aanæs",
            "Rasmus Ramsbøl Jensen",
            r"M{\"u}ller, Hans",
            "J. van der Waals",
        ])
        self.assertEqual(res["surnames"], ["aanaes", "jensen", "muller", "waals"])
        self.assertEqual(res["surnames_full"], ["aanaes", "jensen", "muller", "van der waals"])
        self.assertEqual(res["first_initials"], ["h"])
        self.assertEqual(res["initials"][1], ["r", "r"])

    def test_math_and_subtitles_in_title(self):
        t = clean_title(r"On $L^2$-Norm Bounds for $\mathcal{O}(n \log n)$: A 2024 Survey")
        self.assertEqual(t["clean"], "on l2 norm bounds for o n log n a 2024 survey")
        self.assertEqual(t["main"], "on l2 norm bounds for o n log n")
        self.assertEqual(t["numbers"], ["2", "2024"])
        self.assertNotIn("for", t["tokens"])
        self.assertIn("bounds", t["tokens"])

    def test_identifiers_and_arxiv_doi(self):
        self.assertEqual(
            clean_doi("https://dx.doi.org/10.48550/arXiv.2310.06825."),
            "10.48550/arxiv.2310.06825",
        )
        self.assertEqual(clean_arxiv_id("10.48550/arXiv.2310.06825"), "2310.06825")
        self.assertEqual(clean_arxiv_id("http://arxiv.org/abs/hep-th/9901001v3"), "hep-th/9901001")
        self.assertEqual(year_from_arxiv_id("hep-th/9901001"), 1999)
        self.assertEqual(year_from_arxiv_id("0905.4720"), 2009)
        self.assertEqual(year_from_arxiv_id("2408.16045"), 2024)

    def test_corporate_and_et_al_authors(self):
        res = clean_authors(["The ATLAS Collaboration", "J. Smith Jr.", "et al."])
        self.assertTrue(res["et_al"])
        self.assertEqual(res["first_surname"], "smith")
        self.assertEqual(res["corporate"], ["the atlas collaboration"])

    def test_venue_cleaning(self):
        v = clean_venue("Proceedings of the 38th International Conference on Machine Learning (ICML 2021)")
        self.assertEqual(v["compact"], "machine learning icml")
        self.assertFalse(v["is_arxiv"])
        self.assertTrue(clean_venue("arXiv preprint arXiv:2310.06825")["is_arxiv"])

    def test_end_to_end_entry_and_reference(self):
        bib = preprocess_bibtex_entry({
            "arxiv_id": "2408.16045",
            "citation_key": "vaswani2017",
            "entry_type": "inproceedings",
            "title": "Attention Is All You Need",
            "authors": ["Ashish Vaswani", "Noam Shazeer"],
            "year": 2017,
            "doi": "https://doi.org/10.48550/arXiv.1706.03762",
            "journal": "31st Conference on Neural Information Processing Systems (NeurIPS 2017)",
            "url": None,
        })
        ref = preprocess_reference({
            "arxiv_id": "2408.16045",
            "ref_arxiv_id": "1706.03762v7",
            "ref_title": "Attention is All you Need",
            "ref_authors": ["A. Vaswani", "N. Shazeer"],
            "ref_submission_date": "2017-06-12",
            "ref_s2_id": "204e3073870fae3d05bcbc2f6a8e263d9b72e776",
        })
        self.assertEqual(bib["title_clean"], ref["title_clean"])
        self.assertEqual(bib["first_surname"], ref["first_surname"])
        self.assertEqual(bib["arxiv_id_extracted"], ref["ref_arxiv_id"])
        self.assertEqual(bib["year"], ref["year"])


if __name__ == "__main__":
    unittest.main()
