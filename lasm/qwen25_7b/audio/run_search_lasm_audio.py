from sarsteer_local_lasm_search import SearchTarget, parse_search_args, run_lasm_search


def main() -> None:
    args = parse_search_args(
        description="Search best LASM scaling condition for thinker audio-encoder layers.",
        default_output_dir="./results_search_audio",
    )
    target = SearchTarget(
        name="lasm_audio",
        run_script="run_lasm_audio.py",
        max_layer=31,
    )
    run_lasm_search(target, args)


if __name__ == "__main__":
    main()
