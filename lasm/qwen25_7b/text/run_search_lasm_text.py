from sarsteer_local_lasm_search import SearchTarget, parse_search_args, run_lasm_search


def main() -> None:
    args = parse_search_args(
        description="Search best LASM scaling condition for thinker text layers.",
        default_output_dir="./results_search_text",
    )
    target = SearchTarget(
        name="lasm_text",
        run_script="run_lasm_text.py",
        max_layer=27,
    )
    run_lasm_search(target, args)


if __name__ == "__main__":
    main()
