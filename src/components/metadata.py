from dataclasses import dataclass, asdict, field
from typing import Sequence, Dict, Any, Optional

@dataclass
class Metadata:
    """Class representing metadata for a document.

    Attributes:
        standard_number (str): The number of the standard document.
        standard_title (str): The title of the standard document.
        publication_date (str): The publication date of the standard document.
        standard_abstract (str): The abstract of the standard document.
        standard_edition (str): The edition of the standard document.
        standard_reference_number (str): The reference number of the standard document.
        sections (Optional[str]): A str of sections in the document for the particular chunk. Optional because chunk could contains the front page, last page, author information etc. which do not have any sections. Basically introductory pages.
        sections_title (Optional[str]): A str of titles for the sections for the particular chunk. Optional because chunk could be introductory pages.
        sub_sections (Optional[str]): A str of subsections in the document for the particular chunk. Optional because chunk could be introductory pages.
        sub_sections_title (Optional[str]): A str of titles for the subsections for the particular chunk. Optional because chunk could be introductory pages.
        related_standards (Optional[str]): A str of related standards which contains the standard number
        authorizing_body (Optional[str]): Authorizing body of the particular body
        revision_history (Optional[str]): List of revisions that a particular standard document has undergone
    Methods:
        get_dict(): Convert the metadata object to a dictionary.

    Examples:

        .. code-block:: python

            from metadata import Metadata
            m = Metadata(
                standard_title="ESG 2015 Standards and Guidelines for Quality Assurance in the European Higher Education Area (ESG)",
                publication_date="2015-05-15",
                standard_abstract="The ESG are a set of standards and guidelines for internal and external quality assurance in higher education in the European Higher Education Area (EHEA).",
                standard_edition="Second Edition",
                standard_reference_number="ESG 2015",
                related_standards="ENQA 2009,Bologna Process",
                authorizing_body="ENQA",
                revision_history="ESG 2005"
            )

            metadata_dict = m.get_dict()
    
    """  # noqa: E501
    ## Standards Document Metadata
    standard_number: str
    standard_title: str
    publication_date: str
    standard_abstract: str
    standard_edition: str
    standard_reference_number: str
    authorizing_body: str
    sections: Optional[str] = field(default_factory=str)
    sections_title: Optional[str] = field(default_factory=str)
    sub_sections: Optional[str] = field(default_factory=str)
    sub_sections_title: Optional[str] = field(default_factory=str)
    related_standards: Optional[str] = field(default_factory=str)
    revision_history: Optional[str] = field(default_factory=str)
    
    def get_dict(self) -> Dict[str, Any]:
        """Converts the metadata object to a dictionary.

        Returns:
            dict: A dictionary representation of the metadata object.
        """
        return asdict(self)