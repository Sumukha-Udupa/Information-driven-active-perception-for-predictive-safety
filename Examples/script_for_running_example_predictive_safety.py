import running_example_for_predictive_safety
import running_example_two_for_predictive_safety
import running_example_three_for_predictive_safety
import running_example_four_for_predictive_safety
import running_example_five_for_predictive_safety
import campus_graph_example
import campus_graph_example_9_cameras
import campus_graph_example_9_cameras_multi_init

# Run experiments
# Experiment for k-step predictive safety.
# running_example_for_predictive_safety.running_example_predictive_safety(iter_num=1000, batch_size=2000, V=2000, T=5,
#                                                                         k_steps=1,
#                                                                         alpha=0.01, lr=0.003, prior_compute_flag=0,
#                                                                         num_test_episodes=1000)

# running_example_for_predictive_safety.running_example_predictive_safety(iter_num=1000, batch_size=4000, V=4000, T=5,
#                                                                         k_steps=5,
#                                                                         alpha=0.01, lr=0.001, prior_compute_flag=0,
#                                                                         num_test_episodes=1000)

# running_example_for_predictive_safety.running_example_predictive_safety(iter_num=1000, batch_size=2000, V=2000, T=5,
#                                                                         k_steps=2,
#                                                                         alpha=0.01, lr=0.003, prior_compute_flag=0,
#                                                                         num_test_episodes=1000)

# running_example_two_for_predictive_safety.running_example_predictive_safety(iter_num=3000, batch_size=2000, V=2000, T=5,
#                                                                             k_steps=1,
#                                                                             alpha=0.0, lr=0.003, prior_compute_flag=0)

# running_example_two_for_predictive_safety.running_example_predictive_safety(iter_num=3000, batch_size=2000, V=2000, T=5,
#                                                                             k_steps=1,
#                                                                             alpha=0.0, lr=0.001,
#                                                                             prior_compute_flag=0,
#                                                                             num_test_episodes=1000)

# running_example_two_for_predictive_safety.running_example_predictive_safety(iter_num=5000, batch_size=5000, V=10000, T=5,
#                                                                             k_steps=3,
#                                                                             alpha=0.0, lr=0.0001,
#                                                                             prior_compute_flag=0,
#                                                                             num_test_episodes=1000)

# running_example_three_for_predictive_safety.running_example_predictive_safety(iter_num=3000, batch_size=2000, V=2000,
#                                                                               T=5,
#                                                                               k_steps=1,
#                                                                               alpha=0.0, lr=0.001,
#                                                                               prior_compute_flag=0)

# running_example_four_for_predictive_safety.running_example_predictive_safety(iter_num=3000, batch_size=2000, V=2000,
#                                                                              T=5,
#                                                                              k_steps=1,
#                                                                              alpha=0.0, lr=0.001,
#                                                                              prior_compute_flag=0,
#                                                                              num_test_episodes=10000)

# running_example_five_for_predictive_safety.running_example_predictive_safety(iter_num=3000, batch_size=2000, V=2000,
#                                                                              T=5,
#                                                                              k_steps=1,
#                                                                              alpha=0.0, lr=0.001,
#                                                                              prior_compute_flag=0,
#                                                                              num_test_episodes=10000)


# Experiment for k-step predictive safety with a real-world graph.
# campus_graph_example.campus_example_predictive_safety(iter_num=3000, batch_size=5000, V=10000, T=20, lr=0.001,
#                                                       k_steps=1, alpha=0.0, num_test_episodes=5000)
#
# campus_graph_example.campus_example_predictive_safety(iter_num=10000, batch_size=500, V=500, T=20, lr=0.0001,
#                                                       k_steps=1, alpha=0.0, num_test_episodes=5000)


# campus_graph_example_9_cameras.campus_example_predictive_safety(iter_num=3000, batch_size=10000, V=10000, T=20, lr=0.0001,
#                                                                 k_steps=3, alpha=0.04, num_test_episodes=1000)

#
# campus_graph_example_9_cameras.campus_example_predictive_safety(iter_num=10000, batch_size=10000, V=10000, T=20, lr=0.001,
#                                                                 k_steps=10, alpha=0.0, num_test_episodes=1000)
#
# campus_graph_example_9_cameras_multi_init.campus_example_predictive_safety(iter_num=10000, batch_size=2000, V=2000,
#                                                                            T=30, lr=0.001, k_steps=3, alpha=0.0,
#                                                                            num_test_episodes=1000)


campus_graph_example_9_cameras_multi_init.campus_example_predictive_safety(iter_num=10000, batch_size=10000, V=10000,
                                                                           T=30, lr=0.001, k_steps=3, alpha=0.1,
                                                                           num_test_episodes=1000)
print("End of illustrative examples.")
