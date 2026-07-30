"""RAGTruth attention-hypergraph entrypoint.

The implementation lives in ``build_ragtruth_hypergraphs`` so data joining,
token-label alignment, full-context all-layer/all-head attention capture, and
the original sparse hypergraph construction remain independently testable.
"""

from build_ragtruth_hypergraphs import main

if __name__ == "__main__":
    main()
