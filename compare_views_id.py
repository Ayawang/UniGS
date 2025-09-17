import json
import os
import argparse
def compare_views_id(old_json_path, new_json_path, block_id=3, output_dir="./"):
    """
    Compare views_id for a specific block_id between old and new blocks_info.json files,
    and save the differences to a local file.

    Args:
        old_json_path (str): Path to the old blocks_info.json file.
        new_json_path (str): Path to the new blocks_info.json file.
        block_id (int): Block ID to compare (default: 3).
        output_dir (str): Directory to save the output file (default: current directory).
    """
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Step 1: Load old and new blocks_info.json
    try:
        with open(old_json_path, 'r') as f:
            old_blocks_info = json.load(f)
    except FileNotFoundError:
        print(f"Error: Old JSON file not found at {old_json_path}")
        return
    except json.JSONDecodeError:
        print(f"Error: Invalid JSON format in {old_json_path}")
        return

    try:
        with open(new_json_path, 'r') as f:
            new_blocks_info = json.load(f)
    except FileNotFoundError:
        print(f"Error: New JSON file not found at {new_json_path}")
        return
    except json.JSONDecodeError:
        print(f"Error: Invalid JSON format in {new_json_path}")
        return

    # Step 2: Extract views_id for block_id
    block_id_str = str(block_id)  # JSON keys are strings
    if block_id_str not in old_blocks_info:
        print(f"Error: Block ID {block_id} not found in old blocks_info.json")
        return
    if block_id_str not in new_blocks_info:
        print(f"Error: Block ID {block_id} not found in new blocks_info.json")
        return

    old_views_id = set(old_blocks_info[block_id_str].get("views_id", []))
    new_views_id = set(new_blocks_info[block_id_str].get("views_id", []))

    # Step 3: Compute differences
    added_views = new_views_id - old_views_id  # Views in new but not in old
    removed_views = old_views_id - new_views_id  # Views in old but not in new

    # Step 4: Prepare output
    output_file = os.path.join(output_dir, f"views_id_diff_block_{block_id}.txt")
    with open(output_file, 'w') as f:
        f.write(f"Views ID Differences for Block ID {block_id}\n")
        f.write("=" * 40 + "\n")
        f.write(f"Old views_id count: {len(old_views_id)}\n")
        f.write(f"New views_id count: {len(new_views_id)}\n")
        f.write("\nAdded Views (in new but not in old):\n")
        if added_views:
            f.write(", ".join(map(str, sorted(added_views))) + "\n")
        else:
            f.write("None\n")
        f.write("\nRemoved Views (in old but not in new):\n")
        if removed_views:
            f.write(", ".join(map(str, sorted(removed_views))) + "\n")
        else:
            f.write("None\n")

    # Step 5: Print summary to console
    print(f"Comparison completed for Block ID {block_id}")
    print(f"Old views_id count: {len(old_views_id)}")
    print(f"New views_id count: {len(new_views_id)}")
    print(f"Added views: {len(added_views)}")
    print(f"Removed views: {len(removed_views)}")
    print(f"Differences saved to: {output_file}")

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Compare views_id for block_id=3 between old and new blocks_info.json")
    parser.add_argument("--old_json", "-o", type=str, required=True, help="Path to old blocks_info.json")
    parser.add_argument("--new_json", "-n", type=str, required=True, help="Path to new blocks_info.json")
    parser.add_argument("--block_id", "-b", type=int, default=3, help="Block ID to compare (default: 3)")
    parser.add_argument("--output_dir", "-d", type=str, default="./", help="Output directory for difference file")
    
    args = parser.parse_args()
    
    compare_views_id(args.old_json, args.new_json, args.block_id, args.output_dir)

#python compare_views_id.py --old_json output/3/blocks_info1.json --new_json output/3/blocks_info.json --block_id 3 --output_dir ./output/3