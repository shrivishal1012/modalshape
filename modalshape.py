import numpy as np
from scipy.spatial import Delaunay
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import os
import sys

class MeshEditor:
    def __init__(self, root=None):
        self.root = root or tk.Tk()
        self.root.title("Advanced Mesh Editor")
        self.root.geometry("1200x800")
        
        # Mesh data
        self.nodes = None
        self.triangles = []
        self.selected_triangles = set()
        self.selected_edges = set()
        
        # Visualization
        self.fig = None
        self.ax = None
        self.canvas = None
        self.toolbar = None
        
        # Setup UI
        self.setup_ui()
        
    def setup_ui(self):
        """Set up the user interface with editing controls"""
        # Main container
        main_frame = tk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Left panel - Controls
        control_frame = tk.Frame(main_frame, width=300, bg="#f0f0f0")
        control_frame.pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5)
        
        # Right panel - Visualization
        vis_frame = tk.Frame(main_frame, bg="white")
        vis_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # Control widgets
        tk.Button(control_frame, text="Load Nodes", command=self.load_nodes, 
                 bg="#4CAF50", fg="white").pack(fill=tk.X, pady=5)
        tk.Button(control_frame, text="Generate Mesh", command=self.generate_mesh, 
                 bg="#2196F3", fg="white").pack(fill=tk.X, pady=5)
        
        # Selection controls
        tk.Label(control_frame, text="Selection Mode", bg="#f0f0f0").pack(pady=(10,0))
        self.selection_mode = tk.StringVar(value="triangle")
        tk.Radiobutton(control_frame, text="Triangle", variable=self.selection_mode, 
                      value="triangle", bg="#f0f0f0").pack(anchor=tk.W)
        tk.Radiobutton(control_frame, text="Edge", variable=self.selection_mode, 
                      value="edge", bg="#f0f0f0").pack(anchor=tk.W)
        
        tk.Button(control_frame, text="Select", command=self.enable_selection, 
                 bg="#FFC107", fg="black").pack(fill=tk.X, pady=5)
        tk.Button(control_frame, text="Delete Selected", command=self.delete_selected, 
                 bg="#F44336", fg="white").pack(fill=tk.X, pady=5)
        tk.Button(control_frame, text="Clear Selection", command=self.clear_selection, 
                 bg="#9E9E9E", fg="white").pack(fill=tk.X, pady=5)
        
        # Mesh info table
        tk.Label(control_frame, text="Mesh Elements", bg="#f0f0f0").pack(pady=(10,0))
        self.mesh_table = ttk.Treeview(control_frame, columns=("ID", "Type", "Nodes"), show="headings")
        self.mesh_table.heading("ID", text="ID")
        self.mesh_table.heading("Type", text="Type")
        self.mesh_table.heading("Nodes", text="Nodes")
        self.mesh_table.column("ID", width=50)
        self.mesh_table.column("Type", width=80)
        self.mesh_table.column("Nodes", width=150)
        self.mesh_table.pack(fill=tk.BOTH, expand=True)
        self.mesh_table.bind("<ButtonRelease-1>", self.on_table_select)
        
        # Status bar
        self.status_var = tk.StringVar()
        self.status_var.set("Ready")
        tk.Label(main_frame, textvariable=self.status_var, bd=1, 
                relief=tk.SUNKEN, anchor=tk.W).pack(fill=tk.X)
        
        # Visualization area
        self.fig = plt.figure(figsize=(8, 6))
        self.ax = self.fig.add_subplot(111, projection='3d')
        self.ax.set_xlabel('X')
        self.ax.set_ylabel('Y')
        self.ax.set_zlabel('Z')
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=vis_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        self.toolbar = NavigationToolbar2Tk(self.canvas, vis_frame)
        self.toolbar.update()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Connect click event
        self.canvas.mpl_connect('button_press_event', self.on_click)
    
    def load_nodes(self):
        """Load nodes from file"""
        path = filedialog.askopenfilename(filetypes=[("DAT files", "*.dat"), ("Text files", "*.txt")])
        if not path:
            return
        
        try:
            self.nodes = np.loadtxt(path, delimiter=',', usecols=(1,2,3))
            if len(self.nodes) < 3:
                raise ValueError("Need at least 3 points")
                
            # Add small noise if points are too uniform
            if np.allclose(self.nodes, self.nodes[0], atol=1e-10):
                self.nodes += np.random.uniform(-1e-8, 1e-8, self.nodes.shape)
                
            self.status_var.set(f"Loaded {len(self.nodes)} nodes")
            self.plot_nodes()
            
        except Exception as e:
            messagebox.showerror("Load Error", f"Failed to load nodes:\n{str(e)}")
            self.status_var.set("Load failed")
    
    def generate_mesh(self):
        """Generate triangular mesh"""
        if self.nodes is None:
            messagebox.showwarning("No Data", "Please load nodes first")
            return
            
        try:
            # Check collinearity
            if self.is_collinear(self.nodes):
                raise ValueError("Points are collinear - cannot form triangles")
            
            # Generate mesh with Qhull stabilization
            tri = Delaunay(self.nodes[:, :2], qhull_options="QJ Pp")
            self.triangles = tri.simplices.tolist()
            
            # Validate triangles
            valid_triangles = []
            for i, tri in enumerate(self.triangles):
                a, b, c = self.nodes[tri]
                area = np.linalg.norm(np.cross(b-a, c-a))
                if area > 1e-10:  # Non-degenerate triangle
                    valid_triangles.append(tri)
            
            if not valid_triangles:
                raise ValueError("No valid triangles generated")
                
            self.triangles = valid_triangles
            self.status_var.set(f"Generated {len(self.triangles)} triangles")
            self.update_mesh_table()
            self.plot_mesh()
            
        except Exception as e:
            messagebox.showerror("Mesh Error", f"Mesh generation failed:\n{str(e)}")
            self.status_var.set("Mesh generation failed")
    
    def is_collinear(self, points, tol=1e-6):
        """Check if points are collinear"""
        if len(points) < 3:
            return True
            
        # Method 1: Cross product
        vectors = points[1:] - points[0]
        cross = np.cross(vectors[0], vectors[1])
        if not np.allclose(cross, 0, atol=tol):
            return False
            
        # Method 2: SVD fallback
        try:
            centered = points - np.mean(points, axis=0)
            _, s, _ = np.linalg.svd(centered, full_matrices=False)
            return s[-1] < tol
        except:
            return True
    
    def plot_nodes(self):
        """Plot just the nodes"""
        self.ax.clear()
        self.ax.scatter(self.nodes[:,0], self.nodes[:,1], self.nodes[:,2], c='b', s=20)
        self.ax.set_title("Node Points")
        self.canvas.draw()
    
    def plot_mesh(self):
        """Plot the generated mesh with edges"""
        self.ax.clear()
        
        # Create edge list (avoid duplicates)
        edges = set()
        for tri in self.triangles:
            edges.add(frozenset({tri[0], tri[1]}))
            edges.add(frozenset({tri[1], tri[2]}))
            edges.add(frozenset({tri[2], tri[0]}))
        
        # Plot edges using Line3DCollection
        edge_lines = []
        for edge in edges:
            p1, p2 = self.nodes[list(edge)]
            edge_lines.append([p1, p2])
        
        edge_collection = Line3DCollection(edge_lines, colors='k', linewidths=1, alpha=0.7)
        self.ax.add_collection(edge_collection)
        
        # Plot transparent triangles
        triangles = [self.nodes[tri] for tri in self.triangles]
        face_collection = Poly3DCollection(triangles, alpha=0.2, linewidths=0)
        face_collection.set_facecolor('#1f77b4')
        self.ax.add_collection(face_collection)
        
        # Plot nodes
        self.ax.scatter(self.nodes[:,0], self.nodes[:,1], self.nodes[:,2], c='b', s=20)
        
        # Highlight selected elements
        self.highlight_selected()
        
        self.ax.set_title("Triangular Mesh")
        self.canvas.draw()
    
    def enable_selection(self):
        """Enable selection mode"""
        if not self.triangles:
            messagebox.showwarning("No Mesh", "Generate mesh first")
            return
            
        self.status_var.set(f"Selection mode: {self.selection_mode.get()}")
    
    def on_click(self, event):
        """Handle mouse clicks for selection"""
        if not self.triangles or event.inaxes != self.ax:
            return
            
        # Get click coordinates
        x, y = event.xdata, event.ydata
        if x is None or y is None:
            return
            
        # Find closest element
        if self.selection_mode.get() == "triangle":
            self.select_triangle(x, y)
        else:
            self.select_edge(x, y)
        
        self.highlight_selected()
        self.update_mesh_table()
        self.canvas.draw()
    
    def select_triangle(self, x, y):
        """Select the closest triangle to the click position"""
        # Project all triangles to 2D
        proj_nodes = self.nodes[:, :2]
        
        min_dist = float('inf')
        selected_tri = None
        
        for i, tri in enumerate(self.triangles):
            # Get triangle vertices
            tri_points = proj_nodes[tri]
            
            # Check if point is inside triangle
            if self.point_in_triangle((x,y), tri_points):
                dist = np.linalg.norm(np.mean(tri_points, axis=0) - [x,y])
                if dist < min_dist:
                    min_dist = dist
                    selected_tri = i
        
        if selected_tri is not None:
            if selected_tri in self.selected_triangles:
                self.selected_triangles.remove(selected_tri)
            else:
                self.selected_triangles.add(selected_tri)
    
    def select_edge(self, x, y):
        """Select the closest edge to the click position"""
        proj_nodes = self.nodes[:, :2]
        click_point = np.array([x, y])
        
        min_dist = float('inf')
        selected_edge = None
        
        # Check all edges in all triangles
        for tri in self.triangles:
            for i in range(3):
                edge = (tri[i], tri[(i+1)%3])
                edge_key = frozenset(edge)
                
                p1 = proj_nodes[edge[0]]
                p2 = proj_nodes[edge[1]]
                
                # Calculate distance to edge
                dist = self.point_to_line_distance(click_point, p1, p2)
                
                if dist < min_dist and dist < 0.1:  # Threshold
                    min_dist = dist
                    selected_edge = edge_key
        
        if selected_edge is not None:
            if selected_edge in self.selected_edges:
                self.selected_edges.remove(selected_edge)
            else:
                self.selected_edges.add(selected_edge)
    
    def point_in_triangle(self, point, triangle):
        """Check if a point is inside a triangle (2D)"""
        def sign(a, b, c):
            return (a[0]-c[0])*(b[1]-c[1]) - (b[0]-c[0])*(a[1]-c[1])
        
        b1 = sign(point, triangle[0], triangle[1]) < 0
        b2 = sign(point, triangle[1], triangle[2]) < 0
        b3 = sign(point, triangle[2], triangle[0]) < 0
        
        return (b1 == b2) and (b2 == b3)
    
    def point_to_line_distance(self, point, line_p1, line_p2):
        """Calculate distance from point to line segment"""
        line_vec = line_p2 - line_p1
        point_vec = point - line_p1
        line_len = np.linalg.norm(line_vec)
        line_unit = line_vec / line_len
        
        # Project point onto line
        proj = np.dot(point_vec, line_unit)
        
        if proj < 0:
            return np.linalg.norm(point - line_p1)
        elif proj > line_len:
            return np.linalg.norm(point - line_p2)
        else:
            return np.linalg.norm(point_vec - proj * line_unit)
    
    def highlight_selected(self):
        """Highlight selected elements on the plot"""
        # Clear previous highlights
        for artist in self.ax.collections:
            if hasattr(artist, '_is_highlight'):
                artist.remove()
        
        # Highlight selected triangles
        if self.selected_triangles:
            selected_tris = [self.nodes[list(self.triangles[i])] for i in self.selected_triangles]
            tri_collection = Poly3DCollection(selected_tris, alpha=0.5, linewidths=1)
            tri_collection.set_facecolor('#ff7f0e')
            tri_collection.set_edgecolor('#ff0000')
            tri_collection._is_highlight = True
            self.ax.add_collection(tri_collection)
        
        # Highlight selected edges
        if self.selected_edges:
            edge_lines = []
            for edge in self.selected_edges:
                p1, p2 = self.nodes[list(edge)]
                edge_lines.append([p1, p2])
            
            edge_collection = Line3DCollection(edge_lines, colors='r', linewidths=3, alpha=0.8)
            edge_collection._is_highlight = True
            self.ax.add_collection(edge_collection)
    
    def delete_selected(self):
        """Delete selected elements"""
        if not self.selected_triangles and not self.selected_edges:
            messagebox.showwarning("No Selection", "Select elements to delete first")
            return
            
        # Delete selected triangles
        if self.selected_triangles:
            # Create new triangle list excluding selected ones
            self.triangles = [tri for i, tri in enumerate(self.triangles) 
                             if i not in self.selected_triangles]
            self.selected_triangles = set()
            
        # Delete edges by removing triangles that contain them
        if self.selected_edges:
            new_triangles = []
            for tri in self.triangles:
                keep = True
                # Check if triangle contains any selected edge
                for i in range(3):
                    edge = frozenset({tri[i], tri[(i+1)%3]})
                    if edge in self.selected_edges:
                        keep = False
                        break
                if keep:
                    new_triangles.append(tri)
            
            self.triangles = new_triangles
            self.selected_edges = set()
        
        self.status_var.set(f"Remaining triangles: {len(self.triangles)}")
        self.update_mesh_table()
        self.plot_mesh()
    
    def clear_selection(self):
        """Clear all selections"""
        self.selected_triangles = set()
        self.selected_edges = set()
        self.plot_mesh()
        self.update_mesh_table()
    
    def on_table_select(self, event):
        """Handle selection from the table"""
        selected = self.mesh_table.selection()
        if not selected:
            return
            
        item = selected[0]
        element_type = self.mesh_table.item(item, 'values')[1]
        element_id = int(self.mesh_table.item(item, 'values')[0])
        
        if element_type == "Triangle":
            if element_id in self.selected_triangles:
                self.selected_triangles.remove(element_id)
            else:
                self.selected_triangles.add(element_id)
        elif element_type == "Edge":
            # Find edge by its nodes
            nodes = list(map(int, self.mesh_table.item(item, 'values')[2].split(',')))
            edge_key = frozenset(nodes)
            if edge_key in self.selected_edges:
                self.selected_edges.remove(edge_key)
            else:
                self.selected_edges.add(edge_key)
        
        self.highlight_selected()
        self.canvas.draw()
    
    def update_mesh_table(self):
        """Update the mesh elements table"""
        self.mesh_table.delete(*self.mesh_table.get_children())
        
        # Add triangles
        for i, tri in enumerate(self.triangles):
            node_str = ",".join(map(str, tri))
            self.mesh_table.insert("", "end", values=(i, "Triangle", node_str))
        
        # Add edges (unique)
        edges = set()
        for tri in self.triangles:
            edges.add(frozenset({tri[0], tri[1]}))
            edges.add(frozenset({tri[1], tri[2]}))
            edges.add(frozenset({tri[2], tri[0]}))
        
        for edge in edges:
            node_str = ",".join(map(str, sorted(edge)))
            self.mesh_table.insert("", "end", values=(f"E{len(edges)}", "Edge", node_str))

if __name__ == "__main__":
    try:
        app = MeshEditor()
        app.root.mainloop()
    except Exception as e:
        print(f"Fatal error: {str(e)}")
        sys.exit(1)