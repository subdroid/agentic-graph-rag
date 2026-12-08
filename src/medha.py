"""
This is the main file for the Medha project.
Medha is an agentic graph RAG system that can be your own personal knowledge assistant.
Medha gets more intelligent with each interaction, since it learns from the query, the context, and the response.
"""


import os
import sys

from orchestrator import Orchestrator


def main():
    print("\nWelcome to Medha, your personal knowledge assistant....")
    print("Let's get started...\n")
    print("Type 'quit' to exit.\n")
    print("What would you like to know today?\n\n")
    more_questions = True
    while more_questions:
        question = input("Question: ")
        if question == "quit":
            more_questions = False
            print("Goodbye!")
        else:
            


if __name__ == "__main__":
    main()

