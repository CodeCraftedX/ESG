import pytest
from pipelines.pipeline_basic import MainPipeline
from pipelines.pipeline_parent_child import ParentChildPipeline
from pipelines.pipeline_self_query import SelfQueryPipeline
from components.langfuse import langfuse_handler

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

def test_main_pipeline_langfuse():
    try:
        mp = MainPipeline()
        mp.main_pipeline(langfuse_handler)
    except Exception as e:
        print(e)
        pytest.fail("MainPipelineLangFuse raised an exception")

def test_parent_child_pipeline_langfuse():
    try:
        mp = ParentChildPipeline()
        mp.main_pipeline(langfuse_handler)
    except Exception as e:
        print(e)
        pytest.fail("ParentChildPipelineLangFuse raised an exception")

def test_self_query_pipeline_langfuse():
    try:
        mp = SelfQueryPipeline()
        mp.main_pipeline(langfuse_handler)
    except Exception as e:
        print(e)
        pytest.fail("SelfQueryPipelineLangFuse raised an exception")
