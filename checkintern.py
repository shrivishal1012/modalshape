import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import os
import sdypy as sd
import tempfile
import webbrowser
from pyvis.network import Network

class ModalAnalysisGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Modal Analysis Tool")
        self.root.geometry("1200x700")
        self.root.configure(bg="#f0f0f0")

        # Initialize all attributes
        self.uff_path = None
        self.nodes_path = None
        self.data_loaded = False
        self.node_valid = False
        self.channel_names = []
        self.current_channel_index = 0
        self.mdl = None
        self.current_plot_type = None
        self.current_figure = None
        self.current_axes = None
        self.node_positions = None
        self.node_connections = []
        self.Fn = None
        self.Ztn = None
        self.A = None
        self.frf = None
        self.freqs = None
        self.avg_frf_magnitude = None
        self.snr_estimates = None

        # Build UI
        self.main_pane = tk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        self.main_pane.pack(fill=tk.BOTH, expand=True)

        self.sidebar = tk.Frame(self.main_pane, bg="#e0e0e0")
        self.main_pane.add(self.sidebar, width=350)

        self.plot_frame = tk.Frame(self.main_pane, bg="#ffffff")
        self.main_pane.add(self.plot_frame, stretch='always')

        # Button styling
        btn_style = {
            "font": ("Arial", 12, "bold"),
            "bg": "#007acc",
            "fg": "white",
            "width": 25,
            "padx": 10,
            "pady": 10,
        }

        # Create buttons
        tk.Button(self.sidebar, text="Upload UFF File", command=self.load_uff, **btn_style).pack(pady=5)
        tk.Button(self.sidebar, text="Upload Nodes File", command=self.load_nodes, **btn_style).pack(pady=5)
        tk.Button(self.sidebar, text="Show Stability Chart", command=self.plot_stability_chart, **btn_style).pack(pady=5)
        tk.Button(self.sidebar, text="Show Mode Shapes", command=self.on_mode_shape_button, **btn_style).pack(pady=5)
        tk.Button(self.sidebar, text="Batch Export All Plots", command=self.batch_export_all, **btn_style).pack(pady=5)
        tk.Button(self.sidebar, text="Edit Sensor Data", command=self.edit_sensor_data, **btn_style).pack(pady=5)

        self.snr_label = tk.Label(self.sidebar, text="SNR: Not calculated", font=("Arial", 12), bg="#e0e0e0")
        self.snr_label.pack(pady=10)

        # Sensor table
        self.sensor_table = ttk.Treeview(
            self.sidebar, 
            columns=("Sensor No", "Sensor Location", "X", "Y", "Z", "Rx", "Ry", "Rz"), 
            show="headings",
            height=5
        )
        
        columns = [
            ("Sensor No", 80), 
            ("Sensor Location", 120), 
            ("X", 60), ("Y", 60), ("Z", 60), 
            ("Rx", 60), ("Ry", 60), ("Rz", 60)
        ]
        
        for col, width in columns:
            self.sensor_table.heading(col, text=col)
            self.sensor_table.column(col, width=width, anchor="center")
            
        self.sensor_table.pack(fill=tk.BOTH, expand=True, pady=10)
        self.sensor_table.bind("<Double-1>", self.on_sensor_double_click)

        tk.Label(self.sidebar, text="Select Channel", font=("Arial", 12), bg="#e0e0e0").pack(pady=(10, 0))
        self.channel_selector = ttk.Combobox(self.sidebar, state="readonly")
        self.channel_selector.pack(pady=5)
        self.channel_selector.bind("<<ComboboxSelected>>", self.plot_selected_frf)

    def create_node_connections(self):
        """Safe node connection creation with bounds checking"""
        self.node_connections = []
        n_nodes = len(self.node_positions)
        
        if n_nodes <= 1:
            return
            
        if n_nodes <= 3:  # Fully connect small networks
            for i in range(n_nodes):
                for j in range(i+1, n_nodes):
                    self.node_connections.append((i,j))
            return
            
        k = min(4, n_nodes - 1)  # Limit neighbors for larger networks
        
        for i in range(n_nodes):
            distances = np.linalg.norm(self.node_positions - self.node_positions[i], axis=1)
            nearest = np.argpartition(distances, k+1)[1:k+1]  # Skip self
            for j in nearest:
                if (i,j) not in self.node_connections and (j,i) not in self.node_connections:
                    self.node_connections.append((i,j))

    def perform_modal_fit(self, include_stability=False):
        """Robust modal fitting that works even with poor SNR"""
        try:
            # Force calculation even with bad data
            self.mdl = sd.EMA.Model(self.frf, self.freqs, lower=5, upper=275, pol_order_high=60)
            
            # Always attempt to get poles, even if noisy
            try:
                self.mdl.get_poles()
            except Exception as e:
                messagebox.showwarning("Pole Calculation Warning", 
                    f"Pole calculation had issues:\n{str(e)}\n\n"
                    "Showing stability chart anyway with limited data.")
            
            # Extract frequencies with fallback options
            if hasattr(self.mdl, 'fn'):
                self.Fn = self.mdl.fn if self.mdl.fn is not None else np.array([])
                self.Ztn = self.mdl.xi if hasattr(self.mdl, 'xi') else np.array([])
            elif hasattr(self.mdl, 'nat_freq'):
                self.Fn = self.mdl.nat_freq
                self.Ztn = self.mdl.nat_xi
            else:
                self.Fn = np.array([])
                self.Ztn = np.array([])
            
            # Attempt mode extraction (may fail gracefully)
            try:
                self.A = self.mdl.normal_mode() if len(self.Fn) > 0 else None
            except:
                self.A = None
            
            print(f"Modal fit attempted. Found {len(self.Fn)} modes.")
            
        except Exception as e:
            messagebox.showerror("Modal Fit Error", 
                f"Critical modal fit failure:\n{str(e)}\n\n"
                "Trying to show stability chart with raw data...")
            # Create empty model for visualization
            self.Fn = np.array([])
            self.Ztn = np.array([])
            self.A = None
            self.mdl = type('', (), {'stabchart': lambda self: None})()  # Dummy object

    def try_process_nodes(self):
        """More robust node file processing with better error handling"""
        try:
            if not os.path.exists(self.nodes_path):
                raise FileNotFoundError("Node file does not exist")
                
            data = np.loadtxt(self.nodes_path)
            if len(data.shape) == 1:
                if len(data) >= 4:  # Single line with at least 4 values
                    data = data.reshape(1, -1)
                else:
                    raise ValueError("Each node needs at least ID, X, Y, Z")
                    
            if data.shape[1] < 4:
                raise ValueError("File must contain at least ID, X, Y, Z columns")
                
            self.node_positions = data[:,1:4]  # Take columns 1-3 as X,Y,Z
            self.create_node_connections()
            
            self.node_valid = True
            print(f"Loaded {len(self.node_positions)} nodes with {len(self.node_connections)} connections")
            
        except Exception as e:
            messagebox.showwarning("Node Warning", 
                f"Node file issues:\n{str(e)}\n\n"
                "Modal analysis will still work, but mode shapes disabled.")
            self.node_valid = False
            self.node_positions = None
            self.node_connections = []

    def load_nodes(self):
        path = filedialog.askopenfilename(filetypes=[("DAT files", "*.dat"), ("Text files", "*.txt")])
        if path:
            self.nodes_path = path
            messagebox.showinfo("Nodes Loaded", f"Loaded: {path}")
            self.try_process_nodes()

    def load_uff(self):
        path = filedialog.askopenfilename(filetypes=[("UFF files", "*.uff")])
        if path:
            self.uff_path = path
            messagebox.showinfo("UFF Loaded", f"Loaded: {path}")
            self.try_process_uff()

    def try_process_uff(self):
        try:
            fil = sd.io.uff.UFF(self.uff_path)
            sts = fil.read_sets()
            self.frf = np.vstack([s['data'] for s in sts])
            self.freqs = sts[0]['x']

            self.avg_frf_magnitude = np.mean(np.abs(self.frf), axis=1)
            self.snr_estimates = 20 * np.log10(self.avg_frf_magnitude / np.std(self.frf, axis=1))

            self.sensor_table.delete(*self.sensor_table.get_children())
            self.channel_names = []

            for i in range(len(self.snr_estimates)):
                default_name = f"Ch{i+1}"
                self.sensor_table.insert('', 'end', values=(
                    f"{i+1}", 
                    default_name,
                    "0.0", "0.0", "0.0",  # X, Y, Z
                    "0.0", "0.0", "0.0"   # Rx, Ry, Rz
                ))
                self.channel_names.append(default_name)

            self.channel_selector['values'] = self.channel_names
            self.channel_selector.current(0)

            snr_display = ", ".join(f"{self.channel_names[i]}: {self.snr_estimates[i]:.2f} dB" for i in range(len(self.snr_estimates)))
            self.snr_label.config(text=f"SNR: {snr_display}")

            self.data_loaded = True
            print("FRF data processed.")
        except Exception as e:
            messagebox.showerror("UFF Error", f"Failed to read UFF: {e}")
            self.data_loaded = False

    def clear_plot_frame(self):
        for widget in self.plot_frame.winfo_children():
            widget.destroy()

    def plot_selected_frf(self, event):
        selected = self.channel_selector.get()
        index = self.channel_names.index(selected)
        self.plot_frf_combined(index)

    def plot_frf_combined(self, fi):
        if not self.data_loaded:
            messagebox.showwarning("Warning", "Please upload a UFF file first.")
            return

        self.update_channel_names()
        self.clear_plot_frame()
        self.current_plot_type = "frf"

        fig, axs = plt.subplots(2, 1, figsize=(8, 6))

        axs[0].semilogy(self.freqs, np.abs(self.frf[fi, :]))
        axs[0].set_ylabel("Amplitude [g/N]")
        axs[0].set_title(f"FRF Amplitude - {self.channel_names[fi]}")
        axs[0].grid(True)

        axs[1].plot(self.freqs, np.angle(self.frf[fi, :], deg=True))
        axs[1].set_xlabel("Frequency [Hz]")
        axs[1].set_ylabel("Phase [deg]")
        axs[1].set_yticks(range(-180, 181, 45))
        axs[1].set_ylim(-180, 180)
        axs[1].set_title(f"FRF Phase - {self.channel_names[fi]}")
        axs[1].grid(True)

        fig.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=self.plot_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        NavigationToolbar2Tk(canvas, self.plot_frame).pack()

    def update_channel_names(self):
        self.channel_names = []
        for item in self.sensor_table.get_children():
            values = self.sensor_table.item(item, 'values')
            ch_name = values[1].strip()
            if not ch_name:
                ch_name = f"Ch{values[0]}"
            self.channel_names.append(ch_name)

    def plot_stability_chart(self):
        """Always show stability chart, even with bad data"""
        if not self.data_loaded:
            messagebox.showwarning("Warning", "Please upload a UFF file first.")
            return

        self.update_channel_names()
        self.perform_modal_fit(include_stability=True)

        self.clear_plot_frame()
        self.current_plot_type = "stability"
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        try:
            if hasattr(self.mdl, 'plot_stability_chart'):
                self.mdl.plot_stability_chart(ax=ax)
            else:
                # Fallback: Plot raw FRF if stability chart fails
                ax.semilogy(self.freqs, np.abs(self.frf).mean(axis=0))
                ax.set_title("FRF (Stability Chart Not Available)")
                ax.set_xlabel("Frequency [Hz]")
                ax.set_ylabel("Amplitude")
        except Exception as e:
            ax.plot([], [])
            ax.set_title(f"Stability Chart Failed\n{str(e)}")
            
        ax.grid(True)
        canvas = FigureCanvasTkAgg(fig, master=self.plot_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        NavigationToolbar2Tk(canvas, self.plot_frame).pack()

    def on_mode_shape_button(self):
        """Handle mode shapes with node file validation"""
        if not self.data_loaded:
            messagebox.showwarning("Warning", "Please upload a UFF file first.")
            return
            
        if not self.node_valid:
            messagebox.showwarning("Warning", 
                "Valid node file required for mode shapes.\n"
                "Please upload a proper nodes file first.")
            return

        self.update_channel_names()
        self.perform_modal_fit(include_stability=False)
        
        if self.A is None or self.A.shape[1] == 0:
            messagebox.showwarning("No Modes", 
                "No valid modes found.\n"
                "Possible solutions:\n"
                "1. Check frequency range\n"
                "2. Improve measurement quality\n"
                "3. Try more averages")
            return

        self.show_mode_shapes_pyvis()

    def show_mode_shapes_pyvis(self):
        if not hasattr(self, 'A') or self.A is None or not hasattr(self, 'node_positions'):
            messagebox.showerror("Error", "Mode shapes or node data not available.")
            return

        self.clear_plot_frame()
        self.current_plot_type = "mode_shape"

        # Create a temporary HTML file
        temp_html = tempfile.NamedTemporaryFile(suffix=".html", delete=False)
        temp_html.close()

        # Create a pyvis network
        net = Network(height="600px", width="100%", bgcolor="#222222", font_color="white", notebook=False)
        
        # Get the first 6 modes
        num_modes = min(6, self.A.shape[1])
        
        # Create a frame for mode selection
        mode_frame = tk.Frame(self.plot_frame)
        mode_frame.pack(fill=tk.X, pady=5)
        
        # Create buttons for each mode
        for i in range(num_modes):
            mode_btn = tk.Button(
                mode_frame, 
                text=f"Mode {i+1} ({self.Fn[i]:.1f} Hz)", 
                command=lambda idx=i: self.visualize_single_mode(idx, temp_html.name)
            )
            mode_btn.pack(side=tk.LEFT, padx=5)

        # Show the first mode by default
        self.visualize_single_mode(0, temp_html.name)

    def visualize_single_mode(self, mode_idx, html_path):
        if not hasattr(self, 'A') or self.A is None or not hasattr(self, 'node_positions'):
            return

        # Create a new pyvis network
        net = Network(height="600px", width="100%", bgcolor="#222222", font_color="white", notebook=False)
        net.toggle_physics(False)  # Disable physics for static layout
        
        # Get mode shape data for this mode
        mode_data = self.A[:, mode_idx].real
        mode_data_normalized = mode_data / np.max(np.abs(mode_data))  # Normalize to [-1, 1]
        
        # Scale factor for visualization
        scale_factor = 50
        
        # Add nodes with positions scaled by mode shape
        for i, (x, y, z) in enumerate(self.node_positions):
            # Displacement in Z direction (for visualization)
            displacement = mode_data_normalized[i] * scale_factor
            net.add_node(
                i, 
                label=str(i), 
                x=x, 
                y=y, 
                z=z + displacement,  # Add displacement to Z coordinate
                color=self.get_color_for_value(mode_data_normalized[i]),
                size=10 + 5 * abs(mode_data_normalized[i])
            )
        
        # Add connections between nodes
        for i, j in self.node_connections:
            net.add_edge(i, j, width=1, color="#666666")
        
        # Set the title
        net.set_options(f"""
        {{
            "nodes": {{
                "scaling": {{
                    "min": 5,
                    "max": 15
                }}
            }},
            "edges": {{
                "smooth": false
            }},
            "physics": {{
                "enabled": false
            }}
        }}
        """)
        
        # Save to HTML
        net.save_graph(html_path)
        
        # Display in the GUI
        self.display_html_in_tk(html_path)

    def get_color_for_value(self, value):
        """Return a color based on normalized mode shape value (-1 to 1)"""
        # Red for positive, blue for negative
        r = int(max(0, min(255, 255 * value))) if value > 0 else 0
        b = int(max(0, min(255, -255 * value))) if value < 0 else 0
        return f"rgb({r},0,{b})"

    def display_html_in_tk(self, html_path):
        """Display the HTML visualization in the Tkinter window"""
        # Clear previous widgets
        for widget in self.plot_frame.winfo_children():
            if isinstance(widget, tk.Frame) and widget.winfo_name() != "!frame":  # Keep the mode buttons frame
                continue
            widget.destroy()
        
        # Create a WebView widget (using a simple approach with webbrowser)
        try:
            # Open in default browser (simple approach)
            webbrowser.open(f"file://{html_path}")
            label = tk.Label(self.plot_frame, text="Mode shape visualization opened in your web browser.\nCheck your browser window.", 
                           font=("Arial", 12))
            label.pack(expand=True, fill=tk.BOTH)
        except Exception as e:
            messagebox.showerror("Display Error", f"Could not display visualization: {e}")

    def batch_export_all(self):
        if not self.data_loaded:
            messagebox.showwarning("Warning", "Please upload a UFF file first.")
            return

        self.update_channel_names()
        dir_path = filedialog.askdirectory(title="Select Folder to Save Plots")
        if not dir_path:
            return

        ext = ".png"

        for fi, name in enumerate(self.channel_names):
            fig1, ax1 = plt.subplots()
            ax1.semilogy(self.freqs, np.abs(self.frf[fi, :]))
            ax1.set_title(f"FRF Amplitude - {name}")
            ax1.set_xlabel("Frequency [Hz]")
            ax1.set_ylabel("Amplitude")
            ax1.grid(True)
            fig1.savefig(os.path.join(dir_path, f"frf_amplitude_{name}{ext}"))
            plt.close(fig1)

            fig2, ax2 = plt.subplots()
            ax2.plot(self.freqs, np.angle(self.frf[fi, :], deg=True))
            ax2.set_title(f"FRF Phase - {name}")
            ax2.set_xlabel("Frequency [Hz]")
            ax2.set_ylabel("Phase")
            ax2.grid(True)
            fig2.savefig(os.path.join(dir_path, f"frf_phase_{name}{ext}"))
            plt.close(fig2)

        self.perform_modal_fit()
        if self.A is None or self.A.shape[1] == 0 or not self.node_valid:
            messagebox.showwarning("Export Warning", "Mode shape export skipped due to invalid node layout.")
            return

        # Export mode shapes using pyvis
        for mi in range(min(6, self.A.shape[1])):
            net = Network(height="800px", width="100%", bgcolor="#222222", font_color="white", notebook=False)
            net.toggle_physics(False)
            
            mode_data = self.A[:, mi].real
            mode_data_normalized = mode_data / np.max(np.abs(mode_data))
            scale_factor = 50
            
            for i, (x, y, z) in enumerate(self.node_positions):
                displacement = mode_data_normalized[i] * scale_factor
                net.add_node(
                    i, 
                    label=str(i), 
                    x=x, 
                    y=y, 
                    z=z + displacement,
                    color=self.get_color_for_value(mode_data_normalized[i]),
                    size=10 + 5 * abs(mode_data_normalized[i])
                )
            
            for i, j in self.node_connections:
                net.add_edge(i, j, width=1, color="#666666")
            
            # Save as HTML
            html_path = os.path.join(dir_path, f"mode_shape_{mi}.html")
            net.save_graph(html_path)

        messagebox.showinfo("Export Complete", f"Plots saved to {dir_path}")

    def edit_sensor_data(self):
        if not self.data_loaded:
            messagebox.showwarning("Warning", "Please upload a UFF file first.")
            return

        selected_item = self.sensor_table.selection()
        if not selected_item:
            messagebox.showwarning("Warning", "Please select a sensor from the table.")
            return

        self.on_sensor_double_click(None)

    def on_sensor_double_click(self, event):
        selected_item = self.sensor_table.selection()
        if not selected_item:
            return

        item = selected_item[0]
        values = self.sensor_table.item(item, 'values')

        # Create edit dialog
        edit_window = tk.Toplevel(self.root)
        edit_window.title("Edit Sensor Data")
        edit_window.geometry("400x300")
        edit_window.grab_set()

        tk.Label(edit_window, text="Sensor Location:").grid(row=0, column=0, padx=5, pady=5, sticky="e")
        location_entry = tk.Entry(edit_window)
        location_entry.grid(row=0, column=1, padx=5, pady=5)
        location_entry.insert(0, values[1])

        coords = ["X", "Y", "Z"]
        rotations = ["Rx", "Ry", "Rz"]

        for i, coord in enumerate(coords):
            tk.Label(edit_window, text=f"{coord}:").grid(row=i+1, column=0, padx=5, pady=5, sticky="e")
            entry = tk.Entry(edit_window)
            entry.grid(row=i+1, column=1, padx=5, pady=5)
            entry.insert(0, values[2+i])

        for i, rot in enumerate(rotations):
            tk.Label(edit_window, text=f"{rot}:").grid(row=i+4, column=0, padx=5, pady=5, sticky="e")
            entry = tk.Entry(edit_window)
            entry.grid(row=i+4, column=1, padx=5, pady=5)
            entry.insert(0, values[5+i])

        def save_changes():
            new_values = list(values)
            new_values[1] = location_entry.get()
            
            for i in range(3):  # Update coordinates
                new_values[2+i] = edit_window.grid_slaves(row=i+1, column=1)[0].get()
            
            for i in range(3):  # Update rotations
                new_values[5+i] = edit_window.grid_slaves(row=i+4, column=1)[0].get()
            
            self.sensor_table.item(item, values=new_values)
            edit_window.destroy()

        tk.Button(edit_window, text="Save", command=save_changes).grid(row=7, column=0, columnspan=2, pady=10)


if __name__ == "__main__":
    root = tk.Tk()
    app = ModalAnalysisGUI(root)
    root.mainloop()