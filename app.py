import streamlit as st
import numpy as np
import random
import matplotlib.pyplot as plt
import requests
import time
from io import BytesIO

st.set_page_config(page_title='Carbon-Aware Cloud Scheduler', layout='wide')

# ----------------------------
# 1. Live Carbon Intensity API
# ----------------------------

def get_carbon_intensity(zone_code):
    try:
        url = f"https://api.co2signal.com/v1/latest?countryCode={zone_code}"
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            data = response.json()
            carbon_intensity = data.get('data', {}).get('carbonIntensity', None)
            if carbon_intensity:
                return carbon_intensity
        return None
    except:
        return None

def get_available_zones():
    return {
        'US': 'United States', 'US-CAL-CISO': 'California, USA', 'DE': 'Germany',
        'GB': 'United Kingdom', 'FR': 'France', 'IN-SO': 'Southern India',
        'IN-NO': 'Northern India', 'AU-NSW': 'Australia (NSW)', 'JP': 'Japan',
        'CN': 'China', 'CA-ON': 'Ontario, Canada', 'BR': 'Brazil', 'ES': 'Spain',
        'IT': 'Italy', 'NL': 'Netherlands'
    }

# ----------------------------
# 2. Task & Server Generation
# ----------------------------

def generate_tasks(n_tasks, cpu_range, ram_range, duration_range, deadline_range):
    tasks = []
    for i in range(n_tasks):
        tasks.append({
            "id": i,
            "cpu_req": random.randint(*cpu_range),
            "ram_req": random.randint(*ram_range),
            "duration": random.randint(*duration_range),
            "deadline": random.randint(*deadline_range),
            "depends_on": []
        })
    return tasks

def create_servers(server_configs):
    servers = []
    for i, config in enumerate(server_configs):
        live_ci = get_carbon_intensity(config['zone'])
        carbon_intensity = live_ci if live_ci else config['fallback_ci']
        servers.append({
            "id": i,
            "cpu": config['cpu'],
            "ram": config['ram'],
            "location": config['location'],
            "zone": config['zone'],
            "carbon_intensity": carbon_intensity,
            "data_source": "Live API" if live_ci else "Simulated"
        })
        time.sleep(0.2)
    return servers

# ----------------------------
# 3. Fitness & GA Functions
# ----------------------------

def compute_carbon(chromosome, tasks, servers):
    total = 0
    capacity_cpu = [0]*len(servers)
    capacity_ram = [0]*len(servers)
    for i, s_id in enumerate(chromosome):
        t = tasks[i]
        srv = servers[s_id]
        capacity_cpu[s_id] += t["cpu_req"]
        capacity_ram[s_id] += t["ram_req"]
        total += t["duration"] * t["cpu_req"] * (srv["carbon_intensity"] / 1000)
    penalty = 0
    for j, srv in enumerate(servers):
        if capacity_cpu[j] > srv["cpu"]:
            penalty += (capacity_cpu[j] - srv["cpu"]) * 500
        if capacity_ram[j] > srv["ram"]:
            penalty += (capacity_ram[j] - srv["ram"]) * 300
    return total + penalty

def init_population(pop_size, n_tasks, n_servers):
    return [[random.randint(0, n_servers-1) for _ in range(n_tasks)] for _ in range(pop_size)]

def selection(pop, fitness_vals):
    i, j = random.sample(range(len(pop)), 2)
    return pop[i] if fitness_vals[i] < fitness_vals[j] else pop[j]

def crossover(p1, p2):
    point = random.randint(1, len(p1)-2)
    c1 = p1[:point] + p2[point:]
    c2 = p2[:point] + p1[point:]
    return c1, c2

def mutate(ch, n_servers, mutation_rate=0.1):
    for i in range(len(ch)):
        if random.random() < mutation_rate:
            ch[i] = random.randint(0, n_servers-1)
    return ch

def GA_main(tasks, servers, pop_size=30, generations=100, mutation_rate=0.1):
    n_tasks, n_servers = len(tasks), len(servers)
    population = init_population(pop_size, n_tasks, n_servers)
    best_fit_progress = []
    for gen in range(generations):
        fitness_vals = [compute_carbon(ch, tasks, servers) for ch in population]
        new_pop = []
        for _ in range(pop_size//2):
            p1 = selection(population, fitness_vals)
            p2 = selection(population, fitness_vals)
            c1, c2 = crossover(p1, p2)
            new_pop.append(mutate(c1, n_servers, mutation_rate))
            new_pop.append(mutate(c2, n_servers, mutation_rate))
        population = new_pop
        best_fit = min(fitness_vals)
        best_fit_progress.append(best_fit)
    final_fitness = [compute_carbon(ch, tasks, servers) for ch in population]
    best_index = np.argmin(final_fitness)
    return population[best_index], best_fit_progress

# ----------------------------
# 4. Visualization Function
# ----------------------------

def create_visualizations(best_solution, progress, tasks, servers):
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2,2, figsize=(12,8))
    ax1.plot(progress, color='green', marker='o')
    ax1.set_title('GA Convergence')

    server_task_count = [0]*len(servers)
    for s_id in best_solution:
        server_task_count[s_id]+=1
    ax2.bar(range(len(servers)), server_task_count, color='blue')
    ax2.set_title('Task Distribution')

    ci_values = [srv['carbon_intensity'] for srv in servers]
    ax3.barh(range(len(servers)), ci_values, color='purple')
    ax3.set_yticks(range(len(servers)))
    ax3.set_yticklabels([srv['location'] for srv in servers])
    ax3.set_title('Server Carbon Intensity')

    cpu_used = [0]*len(servers)
    for i, s_id in enumerate(best_solution):
        cpu_used[s_id]+=tasks[i]['cpu_req']
    cpu_capacity = [srv['cpu'] for srv in servers]
    x = np.arange(len(servers))
    width=0.35
    ax4.bar(x-width/2, cpu_used, width, label='Used', color='red')
    ax4.bar(x+width/2, cpu_capacity, width, label='Capacity', color='grey')
    ax4.set_title('CPU Utilization')
    ax4.legend()

    buf = BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format='png')
    buf.seek(0)
    return buf

# ----------------------------
# 5. Streamlit UI
# ----------------------------

st.title('🌱 Carbon-Aware Cloud Task Scheduler')
st.write('Optimized task allocation using Genetic Algorithm and live carbon data')

# Task Inputs
n_tasks = st.slider('Number of Tasks', 5, 50, 12)
cpu_min, cpu_max = st.number_input('CPU Min (cores)',1,16,1), st.number_input('CPU Max (cores)',1,16,8)
ram_min, ram_max = st.number_input('RAM Min (GB)',1,64,4), st.number_input('RAM Max (GB)',1,64,32)
dur_min, dur_max = st.number_input('Duration Min (hrs)',1,24,1), st.number_input('Duration Max (hrs)',1,24,5)
dead_min, dead_max = st.number_input('Deadline Min (hrs)',1,48,6), st.number_input('Deadline Max (hrs)',1,48,20)

# Server Inputs
zones = get_available_zones()
n_servers = st.slider('Number of Servers', 2,5,3)
server_configs=[]
for i in range(n_servers):
    st.markdown(f'**Server {i+1}**')
    cpu = st.number_input(f'Server {i+1} CPU (cores)', 1, 64, 8)
    ram = st.number_input(f'Server {i+1} RAM (GB)', 1, 256, 32)
    location = st.text_input(f'Server {i+1} Location', f'Server{i+1}')
    zone = st.selectbox(f'Server {i+1} Zone', list(zones.keys()))
    fallback_ci = st.number_input(f'Server {i+1} Fallback Carbon Intensity', 0, 1000, 200)
    server_configs.append({
        'cpu': cpu,
        'ram': ram,
        'location': location,
        'zone': zone,
        'fallback_ci': fallback_ci
    })

# Run Scheduler Button
if st.button("Run Scheduler"):
    tasks = generate_tasks(n_tasks, (cpu_min, cpu_max), (ram_min, ram_max),
                           (dur_min, dur_max), (dead_min, dead_max))
    servers = create_servers(server_configs)
    best_solution, progress = GA_main(tasks, servers)
    buf = create_visualizations(best_solution, progress, tasks, servers)
    st.image(buf)
