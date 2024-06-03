import os
import pytest

import sys
sys.path.append("./src")

from pipelines.pipeline_basic import MainPipeline
from pipelines.pipeline_parent_child import ParentChildPipeline
from pipelines.pipeline_self_query import SelfQueryPipeline

from components.langfuse import langfuse_handler

def test_main_pipeline():
    try:
        parent = os.path.dirname(os.path.dirname(__file__))
        media_path = os.path.join(parent, 'media')
        mp = MainPipeline(docs_folder_path=media_path)
        mp.main_pipeline()
    except Exception as e:
        print(e)
        pytest.fail("MainPipeline raised an exception")

def test_parent_child_pipeline():
    try:
        parent = os.path.dirname(os.path.dirname(__file__))
        media_path = os.path.join(parent, 'media')
        mp = ParentChildPipeline(docs_folder_path=media_path)
        mp.main_pipeline()
    except Exception as e:
        print(e)
        pytest.fail("ParentChildPipeline raised an exception")

def test_self_query_pipeline():
    try:
        parent = os.path.dirname(os.path.dirname(__file__))
        media_path = os.path.join(parent, 'media')
        mp = SelfQueryPipeline(docs_folder_path=media_path)
        mp.main_pipeline()
    except Exception as e:
        print(e)
        pytest.fail("SelfQueryPipeline raised an exception")

def test_main_pipeline_langfuse():
    try:
        parent = os.path.dirname(os.path.dirname(__file__))
        media_path = os.path.join(parent, 'media')
        mp = MainPipeline(docs_folder_path=media_path)
        mp.main_pipeline(langfuse_handler)
    except Exception as e:
        print(e)
        pytest.fail("MainPipelineLangFuse raised an exception")

def test_parent_child_pipeline_langfuse():
    try:
        parent = os.path.dirname(os.path.dirname(__file__))
        media_path = os.path.join(parent, 'media')
        mp = ParentChildPipeline(docs_folder_path=media_path)
        mp.main_pipeline(langfuse_handler)
    except Exception as e:
        print(e)
        pytest.fail("ParentChildPipelineLangFuse raised an exception")

def test_self_query_pipeline_langfuse():
    try:
        parent = os.path.dirname(os.path.dirname(__file__))
        media_path = os.path.join(parent, 'media')
        mp = SelfQueryPipeline(docs_folder_path=media_path)
        mp.main_pipeline(langfuse_handler)
    except Exception as e:
        print(e)
        pytest.fail("SelfQueryPipelineLangFuse raised an exception")
