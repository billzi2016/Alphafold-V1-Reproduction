from af1_repro.fasta.parser import parse_fasta_text


def test_parse_single_fasta_entry() -> None:
    text = ">target\nACDEFG\n"
    entries = parse_fasta_text(text)
    assert len(entries) == 1
    assert entries[0].header == "target"
    assert entries[0].sequence == "ACDEFG"


def test_parse_multiple_fasta_entries() -> None:
    text = ">a\nAAAA\n>b\nCCCC\n"
    entries = parse_fasta_text(text)
    assert [entry.header for entry in entries] == ["a", "b"]

