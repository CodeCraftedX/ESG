from dataclasses import dataclass, asdict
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
        sections (Optional[Sequence[str]]): A sequence of sections in the document for the particular chunk. Optional because chunk could contains the front page, last page, author information etc. which do not have any sections. Basically introductory pages.
        sections_title (Optional[Sequence[str]]): A sequence of titles for the sections for the particular chunk. Optional because chunk could be introductory pages.
        sub_sections (Optional[Sequence[str]]): A sequence of subsections in the document for the particular chunk. Optional because chunk could be introductory pages.
        sub_sections_title (Optional[Sequence[str]]): A sequence of titles for the subsections for the particular chunk. Optional because chunk could be introductory pages.
        page_number (int): The page numbers in which the chunk information is divided.

    Methods:
        get_dict(): Convert the metadata object to a dictionary.

    Examples:

        .. code-block:: python

            from metadata import Metadata
            m = Metadata(
                standard_number="123456",
                standard_title="Example Standard",
                publication_date="2024-05-24",
                standard_abstract="This is an example abstract.",
                standard_edition="First Edition",
                standard_reference_number="REF123",
                sections=["Section 1", "Section 2"],
                sections_title=["Title 1", "Title 2"],
                sub_sections=["Subsection 1", "Subsection 2"],
                sub_sections_title=["Subsection Title 1", "Subsection Title 2"],
                page_number=[10,11],
                related_standards=["ISO:14001", "ISO:9001"],
                authorizing_body="ISO",
                revision_history=["ISO:14001"]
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
    ## Useful for Referencing
    sections: Optional[Sequence[str]]
    sections_title: Optional[Sequence[str]]
    sub_sections: Optional[Sequence[str]]
    sub_sections_title: Optional[Sequence[str]]
    page_number: Sequence[int]
    ## Useful for metadata based retriever search
    related_standards: Sequence[str]
    authorizing_body: str
    revision_history: Sequence[str]
    
    def get_dict(self) -> Dict[str, Any]:
        """Converts the metadata object to a dictionary.

        Returns:
            dict: A dictionary representation of the metadata object.
        """
        return asdict(self)