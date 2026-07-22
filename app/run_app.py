#!/usr/bin/env python3
"""
Launcher script for Fintech Risk Command Center
"""

import subprocess
import sys
import os
from pathlib import Path

def check_requirements():
    """Check if required packages are installed."""
    required_packages = [
        'streamlit',
        'pandas',
        'plotly',
        'numpy'
    ]

    missing_packages = []
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)

    if missing_packages:
        print("❌ Missing required packages:")
        for pkg in missing_packages:
            print(f"   - {pkg}")
        print("\nInstall with: pip install -r requirements.txt")
        return False

    return True

def check_models():
    """Check if trained models exist."""
    model_dir = Path("../models")
    required_files = [
        "xgboost_model.pkl",
        "isolation_forest_model.pkl",
        "feature_engineering_pipeline.pkl",
        "ml_models_metadata.json"
    ]

    missing_files = []
    for file in required_files:
        if not (model_dir / file).exists():
            missing_files.append(file)

    if missing_files:
        print("⚠️  Missing model files (app will run in demo mode):")
        for file in missing_files:
            print(f"   - {file}")
        print("\nTrain models with: python scripts/ml_training.py")
        return False

    return True

def main():
    """Launch the Streamlit application."""
    print("🛡️  Fintech Risk Command Center")
    print("=" * 50)

    # Check requirements
    if not check_requirements():
        sys.exit(1)

    # Check models
    models_available = check_models()

    # Get the app directory
    app_dir = Path(__file__).parent
    app_file = app_dir / "streamlit_app.py"

    if not app_file.exists():
        print(f"❌ App file not found: {app_file}")
        sys.exit(1)

    print("\n🚀 Starting Streamlit application...")
    print(f"📁 App location: {app_file}")
    print(f"🤖 ML Models: {'Available' if models_available else 'Demo Mode'}")
    print("\n📊 Opening dashboard at: http://localhost:8501")
    print("\n" + "=" * 50)

    try:
        # Launch Streamlit
        cmd = [sys.executable, "-m", "streamlit", "run", str(app_file)]
        subprocess.run(cmd, cwd=str(app_dir))

    except KeyboardInterrupt:
        print("\n\n👋 Application stopped by user")
    except Exception as e:
        print(f"\n❌ Error launching application: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()