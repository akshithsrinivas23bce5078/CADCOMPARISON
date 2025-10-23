import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from copy import deepcopy
from typing import List, Dict, Any, Tuple

# --- 1. Data Definitions ---

# Use type hinting for clarity
Host = Dict[str, Any]
VM = Dict[str, Any]
Allocation = List[Dict[str, Any]]
Metrics = Dict[str, Any]

INITIAL_HOSTS: List[Host] = [
    {"id": "Host1", "cpu": 64, "ram": 256, "power": 500, "cost": 10},
    {"id": "Host2", "cpu": 32, "ram": 128, "power": 300, "cost": 7},
    {"id": "Host3", "cpu": 16, "ram": 64, "power": 150, "cost": 4},
]

VMS: List[VM] = [
    {"id": "VM1", "cpu": 8, "ram": 32},
    {"id": "VM2", "cpu": 16, "ram": 64},
    {"id": "VM3", "cpu": 4, "ram": 16},
    {"id": "VM4", "cpu": 32, "ram": 128},
]

# --- 2. Algorithm Implementations (Unchanged) ---

def first_fit_decreasing(vms: List[VM], hosts: List[Host]) -> Tuple[Allocation, List[Host], List[str]]:
    """FFD: Sort VMs by demand (CPU+RAM), place in first host that fits."""
    hosts_copy = deepcopy(hosts)
    vms_sorted = sorted(vms, key=lambda x: (x['cpu'] + x['ram']), reverse=True)
    allocation = []
    failed = []
    
    for vm in vms_sorted:
        placed = False
        for host in hosts_copy:
            if host['cpu'] >= vm['cpu'] and host['ram'] >= vm['ram']:
                allocation.append({
                    'vm': vm['id'], 'host': host['id'], 
                    'cpu_used': vm['cpu'], 'ram_used': vm['ram']
                })
                host['cpu'] -= vm['cpu']
                host['ram'] -= vm['ram']
                placed = True
                break
        if not placed:
            failed.append(vm['id'])
    return allocation, hosts_copy, failed


def genetic_algorithm(vms: List[VM], hosts: List[Host]) -> Tuple[Allocation, List[Host], List[str]]:
    """GA: Select host with a high fitness score (balancing resource packing and host efficiency)."""
    hosts_copy = deepcopy(hosts)
    allocation = []
    failed = []
    
    for vm in vms:
        valid_hosts = [h for h in hosts_copy if h['cpu'] >= vm['cpu'] and h['ram'] >= vm['ram']]
        
        if valid_hosts:
            # Fitness: Maximize remaining resources / (power + cost). Favors efficient packing on powerful hosts.
            best_host = max(valid_hosts, key=lambda h: (h['cpu'] + h['ram']) / (h['power'] + h['cost']))
            
            allocation.append({
                'vm': vm['id'], 'host': best_host['id'], 
                'cpu_used': vm['cpu'], 'ram_used': vm['ram']
            })
            best_host['cpu'] -= vm['cpu']
            best_host['ram'] -= vm['ram']
        else:
            failed.append(vm['id'])
    return allocation, hosts_copy, failed


def rl_placement(vms: List[VM], hosts: List[Host]) -> Tuple[Allocation, List[Host], List[str]]:
    """Simulated RL: Simple round-robin placement (mimicking a basic learned load distribution policy)."""
    hosts_copy = deepcopy(hosts)
    allocation = []
    failed = []
    
    for idx, vm in enumerate(vms):
        placed = False
        # Try hosts in round-robin order
        for i in range(len(hosts_copy)):
            host_idx = (idx + i) % len(hosts_copy)
            host = hosts_copy[host_idx]
            
            if host['cpu'] >= vm['cpu'] and host['ram'] >= vm['ram']:
                allocation.append({
                    'vm': vm['id'], 'host': host['id'], 
                    'cpu_used': vm['cpu'], 'ram_used': vm['ram']
                })
                host['cpu'] -= vm['cpu']
                host['ram'] -= vm['ram']
                placed = True
                break
        
        if not placed:
            failed.append(vm['id'])
    return allocation, hosts_copy, failed


def power_aware_placement(vms: List[VM], hosts: List[Host]) -> Tuple[Allocation, List[Host], List[str]]:
    """Power-Aware: Minimize power consumption by choosing the lowest-power host that fits."""
    hosts_copy = deepcopy(hosts)
    vms_sorted = sorted(vms, key=lambda x: (x['cpu'] + x['ram']), reverse=True)
    allocation = []
    failed = []
    
    for vm in vms_sorted:
        valid_hosts = [h for h in hosts_copy if h['cpu'] >= vm['cpu'] and h['ram'] >= vm['ram']]
        
        if valid_hosts:
            # Choose host with minimum power consumption
            best_host = min(valid_hosts, key=lambda h: h['power'])
            
            allocation.append({
                'vm': vm['id'], 'host': best_host['id'], 
                'cpu_used': vm['cpu'], 'ram_used': vm['ram']
            })
            best_host['cpu'] -= vm['cpu']
            best_host['ram'] -= vm['ram']
        else:
            failed.append(vm['id'])
    return allocation, hosts_copy, failed


def ai_blockchain_placement(vms: List[VM], hosts: List[Host]) -> Tuple[Allocation, List[Host], List[str]]:
    """AI+Blockchain: Multi-factor optimization with integrated auditability features."""
    hosts_copy = deepcopy(hosts)
    vms_sorted = sorted(vms, key=lambda x: (x['cpu'] + x['ram']), reverse=True)
    allocation = []
    failed = []
    
    for vm in vms_sorted:
        valid_hosts = [h for h in hosts_copy if h['cpu'] >= vm['cpu'] and h['ram'] >= vm['ram']]
        
        if valid_hosts:
            scores = []
            for host in valid_hosts:
                # 1. Resource Balance Score: Prefer balanced remaining resources
                resource_score = ((host['cpu'] - vm['cpu']) / host['cpu']) + ((host['ram'] - vm['ram']) / host['ram'])
                # 2. Efficiency Score: Higher for low power and low cost
                efficiency_score = 1 / (host['power'] / 100 + host['cost'])
                # 3. Combined Score
                total_score = (resource_score * 0.5) + (efficiency_score * 0.5)
                scores.append((host, total_score))
            
            best_host, best_score = max(scores, key=lambda x: x[1])
            
            # Reasoning for the audit trail/blockchain log
            reasoning = (f"Selected {best_host['id']} (Score: {best_score:.3f}): Optimized for resource balance and low energy footprint "
                        f"({best_host['power']}W / ${best_host['cost']}).")
            
            allocation.append({
                'vm': vm['id'],
                'host': best_host['id'],
                'cpu_used': vm['cpu'],
                'ram_used': vm['ram'],
                'reasoning': reasoning
            })
            best_host['cpu'] -= vm['cpu']
            best_host['ram'] -= vm['ram']
        else:
            failed.append(vm['id'])
    return allocation, hosts_copy, failed


# --- 3. Metrics Calculation (Unchanged) ---
def calculate_metrics(allocation: Allocation, hosts_after: List[Host], hosts_before: List[Host]) -> Metrics:
    """Calculate performance metrics for the allocation"""
    if not allocation:
        return {
            'hosts_used': 0, 'total_power': 0, 'total_cost': 0,
            'avg_cpu_util': 0, 'avg_ram_util': 0, 'vms_placed': 0
        }
    
    used_hosts = set([a['host'] for a in allocation])
    
    # Total power and cost of used hosts
    total_power = sum([h['power'] for h in hosts_before if h['id'] in used_hosts])
    total_cost = sum([h['cost'] for h in hosts_before if h['id'] in used_hosts])
    
    # Calculate utilization for each used host
    cpu_utils = []
    ram_utils = []
    
    for host_id in used_hosts:
        original = next(h for h in hosts_before if h['id'] == host_id)
        current = next(h for h in hosts_after if h['id'] == host_id)
        
        # Calculate used resources (Original - Remaining)
        cpu_used = original['cpu'] - current['cpu']
        ram_used = original['ram'] - current['ram']
        
        # Calculate utilization percentage
        cpu_util = (cpu_used / original['cpu']) * 100 if original['cpu'] > 0 else 0
        ram_util = (ram_used / original['ram']) * 100 if original['ram'] > 0 else 0
        
        cpu_utils.append(cpu_util)
        ram_utils.append(ram_util)
    
    return {
        'hosts_used': len(used_hosts),
        'total_power': total_power,
        'total_cost': total_cost,
        'avg_cpu_util': np.mean(cpu_utils) if cpu_utils else 0,
        'avg_ram_util': np.mean(ram_utils) if ram_utils else 0,
        'vms_placed': len(allocation)
    }

# --- 4. Comparison Function (Unchanged) ---

def run_all_comparisons(vms: List[VM], hosts: List[Host]) -> pd.DataFrame:
    """Executes all algorithms and returns a DataFrame of comparison metrics."""
    algorithms = {
        "First Fit Decreasing": first_fit_decreasing,
        "Genetic Algorithm": genetic_algorithm,
        "Reinforcement Learning": rl_placement,
        "Power-Aware Placement": power_aware_placement,
        "AI + Blockchain": ai_blockchain_placement,
    }
    
    comparison_data = []
    for algo_name, algo_func in algorithms.items():
        # The deepcopy ensures each algorithm starts with fresh host capacities
        allocation, hosts_after, failed = algo_func(vms, deepcopy(hosts))
        metrics = calculate_metrics(allocation, hosts_after, hosts)
        comparison_data.append({
            'Algorithm': algo_name,
            **metrics
        })
    
    return pd.DataFrame(comparison_data)

# --- 5. Streamlit UI (Updated with Similar Algorithm Comparison) ---

st.set_page_config(layout="wide", page_title="VM Placement Algorithm Comparison")

st.title("🖥️ VM Placement Algorithm Comparison")
st.markdown("### Comparing Optimization Strategies for Cloud Resource Management")

# Sidebar for inputs and definitions
with st.sidebar:
    st.header("⚙️ Scenario Configuration")
    
    st.subheader("Available Hosts")
    for host in INITIAL_HOSTS:
        st.info(f"**{host['id']}**: {host['cpu']} CPU, {host['ram']} GB RAM, {host['power']}W, ${host['cost']}/hr")
    
    st.subheader("Virtual Machines")
    for vm in VMS:
        st.success(f"**{vm['id']}**: {vm['cpu']} CPU, {vm['ram']} GB RAM")

# Run the comparison automatically when the page loads
if 'comparison_df' not in st.session_state:
    st.session_state.comparison_df = run_all_comparisons(VMS, INITIAL_HOSTS)

df = st.session_state.comparison_df

st.header("📊 Comprehensive Algorithm Comparison")

# --- Table Display ---
st.subheader("Comparison Metrics Table")

# Highlight min (for cost/hosts) and max (for utilization)
styled_df = df.style.format({
    'total_power': '{:.0f}W',
    'total_cost': '${:.0f}',
    'avg_cpu_util': '{:.1f}%',
    'avg_ram_util': '{:.1f}%',
}).highlight_min(subset=['hosts_used', 'total_power', 'total_cost'], color='#d4edda') \
  .highlight_max(subset=['avg_cpu_util', 'avg_ram_util'], color='#cce5ff') \
  .set_properties(**{'font-size': '14pt'})

st.dataframe(styled_df, use_container_width=True, hide_index=True)

st.markdown("---")

st.subheader("📈 Visual Performance Analysis (4 Key Metrics)")

# --- Row 1: Consolidation and Cost ---
col1, col2 = st.columns(2)

# Figure 1: Hosts Used (Minimal Consolidation)
with col1:
    fig1 = go.Figure()
    fig1.add_trace(go.Bar(x=df['Algorithm'], y=df['hosts_used'], marker_color='#667eea'))
    fig1.update_layout(
        title='1. Hosts Used (Server Consolidation)', 
        yaxis_title='Number of Active Hosts', 
        height=400,
        template="plotly_white"
    )
    st.plotly_chart(fig1, use_container_width=True)

# Figure 2: Total Operational Cost (Opex)
with col2:
    fig2 = go.Figure()
    fig2.add_trace(go.Bar(x=df['Algorithm'], y=df['total_cost'], marker_color='#764ba2'))
    fig2.update_layout(
        title='2. Total Cost of Active Hosts', 
        yaxis_title='Cost ($)', 
        height=400,
        template="plotly_white"
    )
    st.plotly_chart(fig2, use_container_width=True)

# --- Row 2: Power and Placement Success ---
col3, col4 = st.columns(2)

# Figure 3: Total Power Consumption (Energy Efficiency)
with col3:
    fig3 = go.Figure()
    fig3.add_trace(go.Bar(x=df['Algorithm'], y=df['total_power'], marker_color='#ffc107'))
    fig3.update_layout(
        title='3. Total Power Consumption', 
        yaxis_title='Power (W)', 
        height=400,
        template="plotly_white"
    )
    st.plotly_chart(fig3, use_container_width=True)

# Figure 4: VMs Placed (Success Rate)
with col4:
    fig4 = go.Figure()
    fig4.add_trace(go.Bar(x=df['Algorithm'], y=df['vms_placed'], marker_color='#28a745'))
    fig4.update_layout(
        title='4. Total VMs Placed (Success Rate)', 
        yaxis_title='Number of VMs', 
        height=400,
        template="plotly_white"
    )
    st.plotly_chart(fig4, use_container_width=True)


# --- Row 3: Detailed Utilization (The 5th Graph) ---
st.markdown("### 5. Average Resource Utilization (Density Analysis)")
fig5 = go.Figure()
fig5.add_trace(go.Bar(x=df['Algorithm'], y=df['avg_cpu_util'], name='CPU Utilization', marker_color='#a5d6a7'))
fig5.add_trace(go.Bar(x=df['Algorithm'], y=df['avg_ram_util'], name='RAM Utilization', marker_color='#90caf9'))
fig5.update_layout(
    title='Comparison of Resource Utilization on Active Hosts', 
    yaxis_title='Utilization (%)', 
    barmode='group', 
    height=500,
    template="plotly_white"
)
st.plotly_chart(fig5, use_container_width=True)

st.markdown("---")

# --- NEW SECTION: COMPARISON STUDY ---
st.header("📚 Algorithm Comparison Study")
st.markdown("This section provides the context for your implemented algorithms and compares the hybrid **AI + Blockchain** approach to similar advanced techniques.")

# Table 6: Your Algorithm Logic
st.subheader("1. Your Implemented Algorithms and Logic")
comparison_table_data = {
    'Algorithm (Category)': [
        'First Fit Decreasing (FFD) Heuristic', 
        'Genetic Algorithm (GA) Meta-Heuristic', 
        'Reinforcement Learning (RL) Simulation',
        'Power-Aware Placement Heuristic',
        '**AI + Blockchain (Hybrid/Explainable)**'
    ],
    'Primary Objective': [
        'Maximize Host Consolidation', 
        'Maximize Multi-Factor Efficiency', 
        'Achieve Basic Load Distribution',
        'Minimize Power Consumption (Locally)',
        '**Optimal Balance with Transparency & Auditability**'
    ],
    'Key Mechanism': [
        'Sorts VMs large-to-small; places in the **FIRST** host that fits.', 
        'Calculates fitness based on remaining resources / (power + cost).', 
        'Places VMs sequentially across hosts (cyclic order).',
        'Places VMs in the host with the **LOWEST** instantaneous power rating.',
        'Uses **weighted scoring** (Resource Balance + Efficiency) for optimal selection and generates an **audit record**.'
    ]
}
df_study = pd.DataFrame(comparison_table_data)
st.table(df_study)


# --- NEW TABLE & GRAPH: SIMILAR ADVANCED ALGORITHMS ---
st.subheader("2. Comparison to Advanced External Techniques (Conceptual)")
st.markdown("Your **AI + Blockchain** model is a hybrid solution. Here is how it relates to other sophisticated, multi-criteria placement methods that optimize beyond simple consolidation:")

similar_algo_data = {
    'Algorithm Family': [
        'Multi-Objective PSO/ACO', 
        'Deep Reinforcement Learning (DRL)', 
        'Constraint Programming (CP/MILP)'
    ],
    'Similarity to AI + Blockchain': [
        'Uses **multi-factor scoring** (like your AI Score) to balance utilization, cost, and power.', 
        'Uses **AI** to learn an optimal placement policy (like your AI component).', 
        'Focuses on strict **policy compliance** (like your Blockchain component for audit).',
    ],
    'Key Distinction': [
        'Searches for a globally optimal solution iteratively (**slower for real-time**).', 
        'Optimizes for **long-term goals** (e.g., minimum future migration), requiring extensive prior training data.', 
        'Guarantees the mathematically perfect solution, but is **NP-hard** and too slow for dynamic cloud scheduling.'
    ]
}
df_similar_algo = pd.DataFrame(similar_algo_data)
st.table(df_similar_algo)

st.subheader("3. Conceptual Trade-Off Analysis (Pie Charts & Radar)")

# Conceptual Data for Radar Chart (Scale: 1=Low/Poor, 5=High/Good)
radar_df = pd.DataFrame({
    'Algorithm Family': ['Heuristics (FFD)', 'Meta-Heuristics (GA/PSO)', 'Deep RL', 'AI + Blockchain'],
    'Execution Speed': [5, 2, 3, 4], 
    'Optimization Quality': [2, 4, 5, 4], 
    'Multi-Objective Support': [1, 5, 5, 4], 
    'Real-Time Feasibility': [5, 2, 4, 5], 
    'Auditability/Explainability': [5, 3, 1, 5] 
})

categories = ['Execution Speed', 'Optimization Quality', 'Multi-Objective Support', 'Real-Time Feasibility', 'Auditability/Explainability']

# --- PIE CHART GENERATION ---
st.markdown("### Conceptual Priority Breakdown (Pie Charts)")

pie_cols = st.columns(4)

for i, algo in enumerate(radar_df['Algorithm Family']):
    data = radar_df.iloc[i][categories]
    
    fig_pie = go.Figure(data=[go.Pie(
        labels=categories, 
        values=data, 
        hole=.3, 
        marker_colors=['#667eea', '#764ba2', '#ffc107', '#28a745', '#fd7e14']
    )])
    
    fig_pie.update_layout(
        title=f'Priority Breakdown: {algo}',
        height=350, 
        margin=dict(t=50, b=0, l=0, r=0),
        legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5)
    )
    with pie_cols[i]:
        st.plotly_chart(fig_pie, use_container_width=True, key=f'pie_{i}')


# --- RADAR CHART (Still Included as a Comprehensive View) ---
st.markdown("### Comprehensive Trade-Off View (Radar Chart)")

fig_radar = go.Figure()

for index, row in radar_df.iterrows():
    fig_radar.add_trace(go.Scatterpolar(
        r=row[categories].tolist(),
        theta=categories,
        fill='toself',
        name=row['Algorithm Family']
    ))

fig_radar.update_layout(
    polar=dict(
        radialaxis=dict(
            visible=True,
            range=[0, 5],
            tickvals=[1, 2, 3, 4, 5]
        )),
    showlegend=True,
    height=600,
    title="Conceptual Comparison of Placement Algorithm Families (Scale: 1=Low/Slow, 5=High/Good)"
)

st.plotly_chart(fig_radar, use_container_width=True)

st.markdown("""
<div style='background-color:#fff3cd; color:#856404; padding: 10px; border-radius: 5px; margin-top: 15px;'>
    <strong>Note:</strong> These conceptual charts visually demonstrate the theoretical trade-offs between algorithm families, using a standard 1-5 scoring scale.
</div>
""", unsafe_allow_html=True)


st.success("""
### 💡 Conclusion on Hybrid Strategy
Your **AI + Blockchain** algorithm aims to combine the **speed** of a heuristic with the **intelligence** of advanced optimization techniques, while adding the critical component of **trust and regulatory compliance**—a feature largely ignored by traditional algorithms.
""")
