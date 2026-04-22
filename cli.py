"""
CLI interface for the Course Recommender System.
Usage:
    python cli.py --csv coursera_data.csv \
                  --query "machine learning python" \
                  --difficulty beginner \
                  --top 10
"""

import argparse
from recommender import CourseRecommender


def stars(r):
    if not r:
        return "N/A"
    full = round(r)
    return "★" * full + "☆" * (5 - full) + f"  {r:.1f}"


def main():
    parser = argparse.ArgumentParser(description="Hybrid Course Recommender CLI")
    parser.add_argument("--csv",        default="coursera_data.csv", help="Path to CSV")
    parser.add_argument("--query",      required=True, help="Skill interests / query text")
    parser.add_argument("--difficulty", default=None,  help="beginner / intermediate / advanced")
    parser.add_argument("--cert",       default=None,  help="Certificate type filter")
    parser.add_argument("--org",        default=None,  help="Organization filter")
    parser.add_argument("--top",        type=int, default=10, help="Number of results")
    parser.add_argument("--cbf-weight", type=float, default=0.7, help="CBF weight (0–1)")
    parser.add_argument("--r-thresh",   type=float, default=3.5, help="Rating threshold")
    parser.add_argument("--e-thresh",   type=int,   default=1000, help="Enrollment threshold")
    args = parser.parse_args()

    print(f"\n📚  Loading dataset: {args.csv} …")
    rec = CourseRecommender(args.csv,
                            rating_threshold=args.r_thresh,
                            enrollment_threshold=args.e_thresh)
    print(f"    {len(rec.df)} courses indexed.\n")

    print(f"🔍  Query      : {args.query}")
    print(f"🎯  Difficulty : {args.difficulty or 'Any'}")
    print(f"📜  Certificate: {args.cert or 'Any'}")
    print(f"🏫  Org        : {args.org or 'Any'}")
    print(f"⚖️   CBF weight : {args.cbf_weight}  |  KBF weight: {1-args.cbf_weight:.2f}")
    print(f"🚦  Thresholds : rating ≥ {args.r_thresh}  |  enrollment ≥ {args.e_thresh:,}\n")
    print("─" * 70)

    results = rec.recommend(
        query=args.query,
        difficulty=args.difficulty,
        certificate_type=args.cert,
        organization=args.org,
        top_n=args.top,
        cbf_weight=args.cbf_weight,
        kbf_weight=round(1.0 - args.cbf_weight, 2),
    )

    if not results:
        print("No results found. Try relaxing your constraints.")
        return

    for r in results:
        print(f"\n#{r['rank']:02d}  {r['title']}")
        print(f"     Org: {r['organization'] or '—'}  |  "
              f"Diff: {r['difficulty']}  |  "
              f"Cert: {r['certificate_type'] or '—'}")
        print(f"     Rating: {stars(r['rating'])}  |  "
              f"Enrolled: {r['enrolled']:,}")
        print(f"     CBF: {r['cbf_score']:.4f}  |  "
              f"Hybrid: {r['hybrid_score']:.4f}  |  "
              f"Penalty: {r['penalty_factor']:.2f}  |  "
              f"Final: {r['final_score']:.5f}")
        if r["penalty_reasons"]:
            for reason in r["penalty_reasons"]:
                print(f"     ⚠  {reason}")
        skills_preview = ", ".join(r["skills"].split(",")[:4])
        print(f"     Skills: {skills_preview}")
    print("\n" + "─" * 70)


if __name__ == "__main__":
    main()
