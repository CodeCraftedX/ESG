import pytest
from pipelines.pipeline_basic import MainPipeline
from pipelines.pipeline_parent_child import ParentChildPipeline
from pipelines.pipeline_self_query import SelfQueryPipeline

def test_main_pipeline():
    try:
        mp = MainPipeline()
        mp.main_pipeline()
    except Exception as e:
        print(e)
        pytest.fail("MainPipeline raised an exception")

def test_parent_child_pipeline():
    try:
        mp = ParentChildPipeline()
        mp.main_pipeline()
    except Exception as e:
        print(e)
        pytest.fail("ParentChildPipeline raised an exception")

def test_self_query_pipeline():
    try:
        mp = SelfQueryPipeline()
        mp.main_pipeline()
    except Exception as e:
        print(e)
        pytest.fail("SelfQueryPipeline raised an exception")
