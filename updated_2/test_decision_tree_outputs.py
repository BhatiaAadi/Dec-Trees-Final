import json
import os
import warnings
import subprocess
from user_category.use_user_categorization_model import predict_user_category_with_skills
from redo_dec_tree.use_redo_decision_model import predict_redo_decision
from learner_intervention.use_learning_intervention_model import predict_learning_intervention
from topic_priority_manager import TopicPriorityManager

# Suppress sklearn warnings about feature names
warnings.filterwarnings('ignore', message='X does not have valid feature names')
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')

# Step 1: Preprocess sample_users.json using pre.py
subprocess.run(["python3", "pre.py"], check=True)

# Step 2: Load preprocessed user data from JSON file
with open("processed_users.json", "r") as f:
    processed_users = json.load(f)

results = []

# Initialize topic priority managers for each user (separate tracking per user)
user_topic_managers = {}

for user in processed_users:
    # Get or create topic manager for this specific user
    user_id = user["user_id"]
    if user_id not in user_topic_managers:
        user_topic_managers[user_id] = TopicPriorityManager(window_size=3)
    
    topic_manager = user_topic_managers[user_id]
    
    # Use preprocessed features directly
    features = {
        "user_category": {
            "obj_score": user["avg_obj_score"],
            "conf_score": user["avg_conf_score"],
            "conf_trend": user["conf_trend"],
            "redo_count": user["redo_topics_count"],
            "flagged_count": user["flagged_topics_count"],
            "purpose": user["learner_purpose"],
            "prof_goal": user["desired_proficiency"],
            "session": user["session_preference"],
            "time_s": user["avg_time_module"],
            "skill_level": user["skill_level"]
        },
        "redo_decision": {
            "obj_score": user["avg_obj_score"],
            "redo_count": user["redo_topics_count"],
            "flagged_count": user["flagged_topics_count"]
        },
        "learning_intervention": {
            "redo_flag": user["redo_topics_count"] > 0,
            "session_preference": user["session_preference"],
            "time_taken": user["avg_time_module"]
        }
    }

    # Update topic priorities for this specific user/module
    topic_manager.update_topic_tracker(
        user["module_id"],
        user["redo_topics"],
        user["flagged_topics"]
    )
    
    # Get topic priority information
    topic_summary = topic_manager.get_topic_summary()
    
    # User Category with Skill Analysis
    os.chdir(os.path.join(os.path.dirname(__file__), "user_category"))
    user_cat_result = predict_user_category_with_skills(**features["user_category"])
    os.chdir(os.path.join(os.path.dirname(__file__), "../redo_dec_tree".replace("../", "")))
    os.chdir(os.path.join(os.path.dirname(__file__), "redo_dec_tree"))
    redo_pred, redo_conf = predict_redo_decision(**features["redo_decision"])
    os.chdir(os.path.join(os.path.dirname(__file__), "learner_intervention"))
    intervention_pred, intervention_conf, intervention_desc = predict_learning_intervention(**features["learning_intervention"])
    os.chdir(os.path.dirname(__file__))
    results.append({
        "user_id": user["user_id"],
        "module_id": user["module_id"],
        "user_category": {
            "mismatch_pattern": user_cat_result['mismatch_pattern'],
            "personalization_strategy": user_cat_result['personalization_strategy'],
            "confidence": user_cat_result['confidence'],
            "skill_analysis": user_cat_result['skill_analysis']
        },
        "redo_decision": {"decision": redo_pred, "confidence": redo_conf},
        "learning_intervention": {"intervention": intervention_pred, "confidence": intervention_conf, "description": intervention_desc},
        "topic_priorities": {
            "weakness_prompts": topic_summary['weakness_prompts'],
            "topic_details": topic_summary['topic_details']
        }
    })

with open("test_decision_tree_outputs.json", "w") as f:
    json.dump(results, f, indent=2)

print("Test outputs for 5 users with per-user topic priority tracking saved to test_decision_tree_outputs.json")
print("\nTopic Priority Summary:")
print("- Critical topics (in both redo & flagged): Tracked for 3 modules per user")
print("- High priority topics (in either redo or flagged): Tracked for 1 module per user")
print("- Each user has separate topic tracking (no cross-user contamination)")
print("- Weakness prompts generated based on current priority topics per user")
print(f"- Total users processed: {len(processed_users)}")
print(f"- Unique users with topic managers: {len(user_topic_managers)}")

# Show final topic manager state for each user
print(f"\nFinal Topic Manager States by User:")
for user_id, topic_manager in user_topic_managers.items():
    final_summary = topic_manager.get_topic_summary()
    print(f"\nUser {user_id}:")
    if final_summary['topic_details']['critical_topics'] or final_summary['topic_details']['high_priority_topics']:
        if final_summary['topic_details']['critical_topics']:
            print(f"  Critical: {final_summary['topic_details']['critical_topics']}")
        if final_summary['topic_details']['high_priority_topics']:
            print(f"  High Priority: {final_summary['topic_details']['high_priority_topics']}")
        print(f"  Weakness prompts: {len(final_summary['weakness_prompts'])} categories")
    else:
        print(f"  No topics currently being tracked (all have expired from sliding window)")

total_active_topics = sum(len(tm.topic_tracker) for tm in user_topic_managers.values())
print(f"\nTotal active topics across all users: {total_active_topics}")
