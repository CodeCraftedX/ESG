#!/usr/bin/env python3
"""
Evaluation Script for Medical RAG API
Tests the /query endpoint with sample medical questions
"""
import requests
import json
import sys
import time
from typing import List, Dict
import argparse


class RAGEvaluator:
    """Evaluator for RAG API"""

    def __init__(self, api_url: str = "http://localhost:8080"):
        self.api_url = api_url.rstrip('/')
        self.query_endpoint = f"{self.api_url}/query"
        self.status_endpoint = f"{self.api_url}/status"

    def check_api_health(self) -> bool:
        """Check if API is healthy"""
        try:
            response = requests.get(self.status_endpoint, timeout=5)
            if response.status_code == 200:
                data = response.json()
                print(f"✓ API is healthy")
                print(f"  - Collection: {data.get('collection_name')}")
                print(f"  - Documents: {data.get('document_count')}")
                print(f"  - Vectorstore initialized: {data.get('vectorstore_initialized')}")
                print(f"  - Chain initialized: {data.get('chain_initialized')}")
                return True
            else:
                print(f"✗ API returned status code: {response.status_code}")
                return False
        except requests.exceptions.RequestException as e:
            print(f"✗ Failed to connect to API: {e}")
            return False

    def query(self, question: str, k: int = 7) -> Dict:
        """
        Send a query to the RAG API

        Args:
            question: The question to ask
            k: Number of documents to retrieve

        Returns:
            Dict with answer, sources, and metadata
        """
        payload = {
            "question": question,
            "k": k
        }

        try:
            start_time = time.time()
            response = requests.post(
                self.query_endpoint,
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=30
            )
            elapsed_time = time.time() - start_time

            if response.status_code == 200:
                result = response.json()
                result['elapsed_time'] = elapsed_time
                return result
            else:
                return {
                    "error": f"API returned status code {response.status_code}",
                    "detail": response.text
                }

        except requests.exceptions.RequestException as e:
            return {
                "error": "Request failed",
                "detail": str(e)
            }

    def print_result(self, question: str, result: Dict, show_sources: bool = True):
        """Pretty print a query result"""
        print("\n" + "="*80)
        print(f"QUESTION: {question}")
        print("="*80)

        if "error" in result:
            print(f"\n✗ Error: {result['error']}")
            print(f"  Details: {result.get('detail', 'N/A')}")
            return

        print(f"\nANSWER:")
        print("-"*80)
        print(result.get('answer', 'No answer'))
        print()

        if show_sources and 'sources' in result:
            sources = result['sources']
            print(f"\nSOURCES ({len(sources)} documents):")
            print("-"*80)
            for i, source in enumerate(sources, 1):
                page = source.get('page', 'N/A')
                content = source.get('content', '')
                source_file = source.get('source', 'N/A')

                print(f"\n{i}. Page {page} | Source: {source_file}")
                print(f"   {content[:200]}...")

        if 'elapsed_time' in result:
            print(f"\n⏱  Response time: {result['elapsed_time']:.2f}s")

    def run_evaluation(
        self,
        questions: List[str],
        show_sources: bool = True,
        delay: float = 1.0
    ):
        """
        Run evaluation on a list of questions

        Args:
            questions: List of questions to evaluate
            show_sources: Whether to display sources
            delay: Delay between queries in seconds
        """
        print("\n" + "="*80)
        print("MEDICAL RAG API EVALUATION")
        print("="*80)

        # Check API health first
        print("\nChecking API health...")
        if not self.check_api_health():
            print("\n✗ Cannot proceed with evaluation - API is not healthy")
            return

        print(f"\nRunning evaluation with {len(questions)} questions...")

        results = []
        for i, question in enumerate(questions, 1):
            print(f"\n[{i}/{len(questions)}]")

            result = self.query(question)
            self.print_result(question, result, show_sources=show_sources)

            results.append({
                "question": question,
                "result": result
            })

            # Delay between queries
            if i < len(questions) and delay > 0:
                time.sleep(delay)

        # Summary
        print("\n" + "="*80)
        print("EVALUATION SUMMARY")
        print("="*80)

        successful = sum(1 for r in results if "error" not in r["result"])
        failed = len(results) - successful
        avg_time = sum(r["result"].get("elapsed_time", 0) for r in results) / len(results)

        print(f"\nTotal queries: {len(results)}")
        print(f"Successful: {successful}")
        print(f"Failed: {failed}")
        print(f"Average response time: {avg_time:.2f}s")

        return results


# Sample medical questions
SAMPLE_MEDICAL_QUESTIONS = [
    "What is this document about?",
    "What are the main topics covered in this medical document?",
    "What conditions or diseases are discussed?",
    "What treatments or procedures are mentioned?",
    "Are there any guidelines or recommendations provided?",
    "What are the key findings or conclusions?",
    "Are there any contraindications or warnings mentioned?",
    "What diagnostic methods are described?",
]


def main():
    parser = argparse.ArgumentParser(description="Evaluate Medical RAG API")
    parser.add_argument(
        "--url",
        type=str,
        default="http://localhost:8080",
        help="API base URL (default: http://localhost:8080)"
    )
    parser.add_argument(
        "--question",
        type=str,
        help="Single question to ask (if not provided, uses sample questions)"
    )
    parser.add_argument(
        "--no-sources",
        action="store_true",
        help="Don't display source documents"
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.0,
        help="Delay between queries in seconds (default: 1.0)"
    )
    parser.add_argument(
        "--sample-questions",
        action="store_true",
        help="List sample questions and exit"
    )

    args = parser.parse_args()

    # List sample questions
    if args.sample_questions:
        print("\nSample Medical Questions:")
        print("-" * 80)
        for i, q in enumerate(SAMPLE_MEDICAL_QUESTIONS, 1):
            print(f"{i}. {q}")
        return

    # Initialize evaluator
    evaluator = RAGEvaluator(api_url=args.url)

    # Run evaluation
    if args.question:
        # Single question
        print("\n" + "="*80)
        print("SINGLE QUERY EVALUATION")
        print("="*80)

        print("\nChecking API health...")
        if not evaluator.check_api_health():
            print("\n✗ Cannot proceed - API is not healthy")
            sys.exit(1)

        result = evaluator.query(args.question)
        evaluator.print_result(args.question, result, show_sources=not args.no_sources)

    else:
        # Multiple questions
        evaluator.run_evaluation(
            questions=SAMPLE_MEDICAL_QUESTIONS[:5],  # Use first 5 questions
            show_sources=not args.no_sources,
            delay=args.delay
        )


if __name__ == "__main__":
    main()
