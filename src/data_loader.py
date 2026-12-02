"""
Data loader and synthetic patent corpus generator for Patent Novelty Checker.
Contains 400 realistic demonstration records across 8 technical domains.
Label: DEMO DATASET — synthetic patent-like data for academic ML demonstration.
"""

import os
import re
import random
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FILE_PATH = os.path.join(BASE_DIR, "indian_patents_demo.csv")
REAL_DATA_FILE_PATH = os.path.join(BASE_DIR, "real_patents_dataset.csv")
GLOBAL_DATA_FILE_PATH = os.path.join(BASE_DIR, "global_patents_dataset.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
EMBEDDINGS_CACHE_PATH = os.path.join(MODELS_DIR, "patent_embeddings.npy")
REAL_EMBEDDINGS_CACHE_PATH = os.path.join(MODELS_DIR, "real_patent_embeddings.npy")
GLOBAL_EMBEDDINGS_CACHE_PATH = os.path.join(MODELS_DIR, "global_patent_embeddings.npy")

DATASET_CONFIGS = {
    "real": {
        "label": "US Real Patents Full-Text (Google Patents — 1,500 Records)",
        "csv_path": REAL_DATA_FILE_PATH,
        "embeddings_cache": "real_patent_embeddings.npy",
        "is_real": True,
    },
    "global": {
        "label": "International Real Patents (CN/JP — 1,000 Records)",
        "csv_path": GLOBAL_DATA_FILE_PATH,
        "embeddings_cache": "global_patent_embeddings.npy",
        "is_real": True,
    },
    "demo": {
        "label": "Indian Demo Corpus (Synthetic — 400 Records)",
        "csv_path": DATA_FILE_PATH,
        "embeddings_cache": "patent_embeddings.npy",
        "is_real": False,
    },
}

REGRESSION_FEATURE_COLS = [
    "number_of_claims",
    "number_of_citations",
    "number_of_inventors",
    "patent_age",
    "number_of_technical_terms",
    "number_of_similar_patents",
    "similarity_score"
]
REGRESSION_TARGET_COL = "novelty_score"

TECH_TERM_STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "for", "in", "to", "with", "by", "on", "from",
    "at", "as", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "comprising", "comprises", "system", "method", "apparatus", "device", "configured",
    "wherein", "claim", "claims", "said", "such", "further", "including", "using", "into",
    "upon", "based", "least", "first", "second", "plurality", "unit", "module"
}

DOMAINS = [
    "Healthcare",
    "Agriculture",
    "IoT & Smart Cities",
    "Electronics & Hardware",
    "Transportation & EV",
    "Energy & Clean Tech",
    "Manufacturing & Robotics",
    "Software & AI"
]

DOMAIN_PATENT_TEMPLATES = {
    "Healthcare": [
        {
            "title": "Smart Wearable ECG Patch for Real-Time Cardiac Arrhythmia Detection and Telemetric Alerting",
            "abstract": "A non-invasive wearable electrocardiogram (ECG) monitoring patch comprising flexible graphene electrodes, an ultra-low power analog front-end, and an embedded micro-neural network. The device samples continuous single-lead cardiac biopotentials, suppresses motion artifacts via adaptive wavelet filtering, and classifies ventricular arrhythmias, atrial fibrillation, and myocardial ischemia with high sensitivity. When anomalous cardiac rhythms are detected, an integrated Bluetooth Low Energy (BLE) module communicates with an emergency smartphone relay, transmitting encrypted diagnostic electrocardiographic strips to a designated cloud clinical registry.",
            "claims": "1. A wearable cardiac monitoring patch comprising: a flexible adhesive substrate having a plurality of dry biopotential electrodes; an analog conditioning circuit configured to amplify cardiac signals; an edge processor executing an embedded convolutional neural network for arrhythmia event detection; and a wireless transmitter configured to broadcast an emergency telemetry payload upon anomalous rhythm classification.\n2. The monitoring patch of claim 1, further comprising a triaxial accelerometer configured to correlate motion artifacts with cardiac signal drift.\n3. A method for continuous cardiac assessment comprising sampling biopotential data, executing spatial wavelet filtering, detecting QRS complex morphology, and triggering wireless distress notification.",
            "ipc_code": "A61B 5/0245",
            "cpc_code": "A61B5/0245",
        },
        {
            "title": "Non-Invasive Optical Blood Glucose Estimation System Using Multi-Wavelength Photoplethysmography",
            "abstract": "An optical spectroscopic apparatus for continuous non-invasive blood glucose estimation. The apparatus incorporates high-intensity narrow-band light-emitting diodes emitting at 940 nm, 1050 nm, and 1300 nm coupled to an optical detector array placed against dermal capillary beds. Transmittance and reflectance spectra are normalized against physiological variables including skin temperature, hemoglobin concentration, and hydration index. A nonlinear regression model correlates absorbance peaks with venous glucose concentration without requiring invasive finger-prick blood extraction.",
            "claims": "1. An optical glucose monitoring apparatus comprising: a multi-wavelength optical emitter configured to illuminate biological tissue at near-infrared wavelengths; an optical detector configured to measure tissue attenuation spectra; a temperature sensor; and an algorithmic processing unit configured to predict blood glucose concentrations using normalized spectral ratios.\n2. The apparatus of claim 1, wherein the multi-wavelength emitter comprises wavelengths selected from 940 nm, 1050 nm, and 1300 nm.\n3. The apparatus of claim 1, wherein physiological skin hydration is compensated via reference baseline calibration.",
            "ipc_code": "A61B 5/1455",
            "cpc_code": "A61B5/1455",
        },
        {
            "title": "Microfluidic Diagnostic Lab-on-a-Chip for Rapid Multiplex Detection of Arboviral Infections",
            "abstract": "A point-of-care microfluidic cartridge for simultaneous differential detection of Dengue, Chikungunya, and Zika viral antigens from whole blood samples. The cartridge integrates capillary plasma separation channels, lyophilized fluorophore-conjugated monoclonal antibody microchambers, and a serpentine passive micromixer. Upon capillary sample introduction, target viral non-structural proteins bind fluorescent probes, yielding distinct optical emission bands detected via a compact laser diode scanner within twenty minutes.",
            "claims": "1. A microfluidic diagnostic cartridge comprising: a microfluidic substrate defining a blood separation membrane; at least three reaction micro-cavities pre-loaded with lyophilized fluorophore-tagged antibodies specific to arboviral antigens; and a passive serpentine micromixing channel leading to an optical detection chamber.\n2. The cartridge of claim 1, wherein said arboviral antigens comprise Dengue NS1 protein and Chikungunya envelope glycoprotein E1.\n3. The cartridge of claim 1, configured for single-use disposable photometric quantification.",
            "ipc_code": "G01N 33/569",
            "cpc_code": "G01N33/56983",
        },
        {
            "title": "AI-Assisted Digital Ophthalmoscope with Deep Learning for Automated Diabetic Retinopathy Screening",
            "abstract": "A portable hand-held fundus imaging device with integrated artificial intelligence for automated diabetic retinopathy classification. The instrument combines wide-field polarized optical illumination with an optical camera sensor and an on-device neural processing engine. The system automatically identifies microaneurysms, hemorrhages, hard exudates, and neovascularization on retinal fundus imagery, generating a standardized diagnostic severity score according to international clinical diabetic retinopathy disease guidelines.",
            "claims": "1. An ophthalmic screening device comprising: a non-mydriatic optical imaging train; an image sensor configured to capture digital retinal fundus images; an inference accelerator executing a convolutional network trained to detect microvascular retinal abnormalities; and a display unit presenting immediate severity grading.\n2. The screening device of claim 1, wherein detected abnormalities comprise microaneurysms, cotton wool spots, and hard exudates.\n3. A computer-implemented method for autonomous ophthalmic grading comprising segmenting retinal vasculature, identifying lesion boundaries, and computing a referral recommendation index.",
            "ipc_code": "A61B 3/12",
            "cpc_code": "A61B3/12",
        },
        {
            "title": "Smart Orthopedic Exoskeleton Knee Brace with Biofeedback Angular Sensors for Post-Operative Rehabilitation",
            "abstract": "An active motorized orthopedic knee brace apparatus designed for guided physical rehabilitation following cruciate ligament reconstruction. The orthosis includes a lightweight carbon-fiber hinge mechanism, magnetorheological variable dampers, flexural strain gauges, and surface electromyography (sEMG) sensors placed over the quadriceps and hamstring muscle groups. A closed-loop microcontroller dynamically adjusts joint resistance and range of motion limits according to real-time patient muscular fatigue and extension angle trajectories.",
            "claims": "1. An orthopedic rehabilitation brace comprising: a hinged structural frame attachable across a human knee joint; an actuator comprising a variable-resistance damper; angular position sensors and surface electromyography electrodes; and a controller programmed to modulate joint flexion resistance based on detected muscular activation levels.\n2. The brace of claim 1, wherein the damper comprises a magnetorheological fluid valve adjusted via pulsed magnetic field coils.\n3. A rehabilitation method providing progressive torque assistance during ambulation exercises.",
            "ipc_code": "A61H 1/02",
            "cpc_code": "A61H1/024",
        }
    ],
    "Agriculture": [
        {
            "title": "Autonomous Agricultural Drone System for Multispectral Crop Health Assessment and Target Spot Spraying",
            "abstract": "An unmanned aerial vehicle (UAV) crop monitoring system equipped with a multi-band spectral camera and an active variable-rate liquid nozzle assembly. The system captures calibrated multispectral imagery across normalized difference vegetation index (NDVI) and red-edge spectral bands. An onboard embedded vision processor executes real-time crop stress segmentation, identifies pest infestations and fungal blight patches, and selectively actuates electrostatic spray nozzles to deliver micro-droplet agrochemical formulations directly to infected plant canopies.",
            "claims": "1. An agricultural drone system comprising: an aerial multi-rotor platform; a multispectral optical payload capturing near-infrared and red-edge reflectance; an onboard computer executing vegetative index segmentation; and a variable-rate spray nozzle assembly triggered selectively over identified stressed foliage coordinates.\n2. The system of claim 1, wherein the spray assembly uses electrostatic charging to enhance droplet adhesion on foliar surfaces.\n3. A method of precision agriculture comprising generating an aerial vegetative index map, isolating diseased crop regions, and dispensing localized micro-doses of treatment agent.",
            "ipc_code": "A01M 7/00",
            "cpc_code": "A01M7/0089",
        },
        {
            "title": "Solar-Powered Automated Smart Drip Irrigation Controller Using Distributed Soil Capacitive Sensor Nodes",
            "abstract": "A self-sustaining agricultural irrigation management system utilizing solar photovoltaic power and wireless mesh soil sensor telemetry. Distributed sensor probes embedded at stratified root-zone depths measure capacitive soil dielectric permittivity, volumetric water content, soil temperature, and electrical conductivity. A centralized edge controller combines moisture telemetry with localized micro-climate evaporative demand forecasts to independently modulate solenoid drip valves, preventing both crop drought stress and waterlogged root conditions.",
            "claims": "1. A smart irrigation system comprising: a plurality of wireless sensor nodes deployed at root-zone depths, each measuring soil moisture via high-frequency capacitive permittivity; a solar-powered base station communicating with said nodes; and motorized solenoid valves controlling drip irrigation lines in accordance with a dynamic soil water depletion threshold.\n2. The system of claim 1, wherein the controller modifies irrigation scheduling based on ambient atmospheric humidity and temperature trends.\n3. The system of claim 1, further comprising automated liquid fertilizer fertigation injectors.",
            "ipc_code": "A01G 25/16",
            "cpc_code": "A01G25/167",
        },
        {
            "title": "Smart Grain Silo Preservation Unit with Multi-Gas Volatile Detection and Automated Inerting Control",
            "abstract": "An automated grain storage preservation and aeration apparatus for preventing post-harvest fungal spoilage and weevil proliferation in bulk grain silos. The system includes an array of solid-state gas sensors monitoring carbon dioxide, phosphine, relative humidity, and fungal volatile organic compounds (VOCs). When microbial respiration spikes are detected, the system automatically activates localized dehumidification fans and injects controlled concentrations of carbon dioxide gas to purge oxygen and inhibit biological degradation.",
            "claims": "1. A grain silo preservation system comprising: a sensor probe array configured for insertion within bulk stored grain, measuring carbon dioxide, temperature, and volatile organic compounds; a ventilation control unit; and an inert gas injection valve actuated when gas sensor thresholds indicate localized microbial proliferation.\n2. The preservation system of claim 1, wherein the inert gas comprises food-grade carbon dioxide or nitrogen.\n3. A method for grain storage protection comprising monitoring biological respiration gases, detecting early fungal infestation, and executing sealed atmospheric purge cycles.",
            "ipc_code": "A01F 25/14",
            "cpc_code": "A01F25/14",
        },
        {
            "title": "AI Edge Vision Tractor Implement for Real-Time Weed Discrimination and Mechanical Micro-Tillage",
            "abstract": "A smart tractor-drawn implement for automated intra-row weed elimination without chemical herbicide dependency. High-speed stereo cameras illuminated by high-frequency LED strobes record video feeds of emerging row crops. A lightweight transformer-based computer vision model running on an edge tensor processor differentiates between crop seedlings (such as cotton, chickpea, and wheat) and invasive weed species. Pneumatically driven micro-tillage tines are rapidly actuated into the topsoil to dislodge weeds while navigating around crop root stems.",
            "claims": "1. An agricultural weed elimination machine comprising: an optical camera array mounted on an agricultural chassis; an artificial intelligence processor classifying crop seedlings versus weeds in real time; and a high-speed pneumatic rotary cultivator mechanism actuated to mechanically excise weeds from the intra-row seedbed.\n2. The machine of claim 1, wherein classification operates invariant to varying natural sunlight illumination using structured strobe pulses.\n3. A method for herbicide-free cultivation comprising acquiring stereo crop imagery, identifying weed spatial coordinates, and striking the weed root zone with micro-actuators.",
            "ipc_code": "A01B 39/18",
            "cpc_code": "A01B39/18",
        }
    ],
    "IoT & Smart Cities": [
        {
            "title": "Decentralized LoRaWAN Mesh Sensor Network for Real-Time Acoustic Municipal Water Pipeline Leak Detection",
            "abstract": "An underground municipal water supply monitoring infrastructure comprising battery-powered acoustic vibro-meter sensor nodes retrofitted onto distribution pipeline valves. The sensor nodes sample pipe wall vibration spectra and cross-correlate acoustic emission anomalies indicative of pressurized leak cavitation. A low-power long-range (LoRaWAN) mesh networking protocol aggregates leak localization vectors, triangulating underground pipeline breach locations within two meters prior to road surface subsidence.",
            "claims": "1. A water distribution pipeline monitoring system comprising: a plurality of acoustic vibration sensor units clamped to pipeline fittings; an ultra-low power microcontroller executing spectral acoustic frequency analysis; and a long-range wireless transceiver transmitting pipeline vibration anomaly packets to an urban utility dashboard.\n2. The system of claim 1, wherein pipeline leak locations are triangulated by time-difference-of-arrival correlation across adjacent acoustic sensor units.\n3. A method for autonomous pipe defect isolation comprising sampling vibro-acoustic signatures, filtering urban background noise, and notifying utility operations.",
            "ipc_code": "G01M 3/24",
            "cpc_code": "G01M3/243",
        },
        {
            "title": "Intelligent Adaptive Streetlight Illumination and Air Quality Mesh Network with Pedestrian Detection",
            "abstract": "A connected municipal street lighting luminaire combining dynamic energy-saving illumination with urban environmental surveillance. Each luminaire integrates dimmable multi-die LED drivers, passive infrared and microwave Doppler motion sensors, and optical particulate matter (PM2.5/PM10) sensors. Luminaires communicate over a self-healing 6LoWPAN mesh topology, raising illumination intensity in synchronous wave fronts as pedestrians or vehicles approach and reporting real-time street-level smog indices to municipal control centers.",
            "claims": "1. An intelligent streetlight assembly comprising: an LED luminaire with dimmable output; a dual-technology Doppler radar and infrared proximity sensor; an environmental particulate air quality sensor; and a wireless mesh communication node interlinked with adjacent luminaire assemblies.\n2. The assembly of claim 1, wherein luminaire brightness transitions from an energy-conserving baseline to full intensity ahead of a detected moving subject trajectory.\n3. The assembly of claim 1, wherein particulate sensor data is aggregated across mesh nodes to build real-time urban pollution heatmaps.",
            "ipc_code": "H05B 47/115",
            "cpc_code": "H05B47/115",
        },
        {
            "title": "Edge-AI Smart Energy Meter with Non-Intrusive Appliance Load Disaggregation and Power Quality Telemetry",
            "abstract": "An intelligent digital electricity metering apparatus capable of single-point high-frequency voltage and current waveform capture. An embedded microcontroller performs high-order harmonic decomposition and active/reactive power transient analysis to run Non-Intrusive Load Monitoring (NILM) classification. The meter decomposes total household energy consumption into individual appliance signatures (such as HVAC units, induction cookers, and refrigeration compressors) while detecting grid voltage sags, power factor anomalies, and illegal current bypass attempts.",
            "claims": "1. A smart electrical meter comprising: current transformer and voltage sampling transducers; an analog front end sampling electrical waveforms at high frequency; a processing unit executing non-intrusive load disaggregation to determine individual appliance power draw; and a wireless network interface for smart grid telemetry.\n2. The smart electrical meter of claim 1, wherein tampering is detected via residual current imbalance between phase and neutral lines.\n3. A computer-implemented load profiling method analyzing harmonic current distortion to categorize consumer electrical appliances.",
            "ipc_code": "G01R 21/133",
            "cpc_code": "G01R21/133",
        }
    ],
    "Electronics & Hardware": [
        {
            "title": "High-Efficiency Gallium Nitride (GaN) Power Converter with Active Thermal Gate Driver Optimization",
            "abstract": "A compact high-frequency power conversion circuit utilizing gallium nitride high-electron-mobility transistors (GaN HEMTs) in a synchronous buck-boost topology. The circuit includes an integrated monolithic gate driver with adaptive slew-rate control and dynamic on-die thermal sensing. By modulating gate discharge resistance in response to junction temperature gradients and drain voltage oscillations, the converter achieves zero-voltage switching across variable loads while suppressing parasitic EMI noise without bulky external passive filters.",
            "claims": "1. A power conversion circuit comprising: at least one gallium nitride field-effect transistor; a gate driver circuit coupled to the transistor gate; an integrated temperature sensing element; and a controller modulating the gate drive impedance during switching transitions in response to sensed transistor temperature.\n2. The circuit of claim 1, wherein switching frequency exceeds one megahertz under synchronous rectification.\n3. A method for optimizing GaN power transistor switching comprising monitoring temperature-dependent rise times and dynamically adjusting gate discharge current.",
            "ipc_code": "H02M 3/158",
            "cpc_code": "H02M3/158",
        },
        {
            "title": "Radiation-Tolerant Microcontroller Watchdog Circuit with Dynamic Triple Modular Redundancy State Sync",
            "abstract": "A fault-tolerant digital processing supervisor architecture for safety-critical aerospace and industrial embedded controllers. The circuit incorporates three independent synchronized core execution pipelines operating on a shared clock with majority-voting logic. A dedicated hardware watchdog supervisor monitors program counter transitions and bus memory parity. Upon detecting single-event upsets or radiation-induced bit flips, the system transparently resynchronizes the corrupted pipeline from valid majority states without rebooting the main CPU.",
            "claims": "1. A fault-tolerant microcontroller supervisory system comprising: three processing cores executing identical instructions in lockstep; majority voting logic coupled to the outputs of each processing core; and a hardware resynchronization unit configured to overwrite register states of a dissenting core with majority data during a single execution clock cycle.\n2. The system of claim 1, further comprising cyclic redundancy checking on all internal cache lines.\n3. A method of transient fault mitigation in integrated circuits maintaining uninterrupted execution across single-event upsets.",
            "ipc_code": "G06F 11/18",
            "cpc_code": "G06F11/18",
        }
    ],
    "Transportation & EV": [
        {
            "title": "Intelligent Smart Protective Helmet with Driver Fatigue Eye-Blink Monitoring and Automated Emergency Collision Alerting",
            "abstract": "A smart protective helmet assembly configured to monitor rider alertness and automate post-collision emergency responses for two-wheeled motor vehicles. The helmet incorporates miniature infrared cameras directed toward the rider ocular region, dual-axis electro-oculography pads, an optical photoplethysmography sensor, and an integrated triaxial inertial measurement unit. An embedded micro-processor detects micro-sleeps, prolonged eyelid closure duration, and head nodding patterns indicative of severe operator fatigue, delivering progressive auditory and vibro-tactile warning pulses. Upon high-g impact detection, the helmet communicates via a Bluetooth link to a paired mobile cellular terminal, automatically broadcasting GPS emergency coordinates and vital biometrics to emergency response agencies.",
            "claims": "1. A protective smart helmet comprising: a helmet shell; an inward-facing infrared optical sensor directed at an eye region of a wearer; a triaxial inertial sensor; a processor configured to analyze eyelid closure duration and detect rider fatigue; and a wireless transceiver configured to transmit an emergency distress packet upon detection of an acceleration impact exceeding an injury threshold.\n2. The smart helmet of claim 1, further comprising vibro-tactile actuators mounted within the helmet lining to deliver awakening pulses upon fatigue determination.\n3. A method for rider safety comprising tracking eye movement patterns, calculating a percentage of eyelid closure (PERCLOS) fatigue index, and triggering wireless distress notification upon impact.",
            "ipc_code": "B62J 27/00",
            "cpc_code": "B62J27/00",
        },
        {
            "title": "Advanced Battery Thermal Management System with Phase Change Material and Liquid Microchannels for Electric Vehicles",
            "abstract": "A hybrid thermal management assembly for high-energy-density lithium-ion battery packs in tropical electric vehicle applications. Cylindrical or prismatic battery cells are enveloped within an extruded composite phase-change material matrix comprising paraffin wax, expanded graphite, and ceramic heat spreaders. Thin aluminum microchannel cold plates circulate dielectric cooling fluid controlled by variable-displacement pumps. The system absorbs rapid heat surges during fast charging and aggressive acceleration, maintaining pack temperatures below 38 degrees Celsius while suppressing thermal runaway propagation.",
            "claims": "1. An electric vehicle battery thermal management system comprising: a plurality of electrochemical battery cells; a composite phase change material surrounding the cells; a cooling plate having microfluidic channels in thermal contact with the phase change material; and a cooling pump modulating coolant flow rate based on predictive heat generation models.\n2. The system of claim 1, wherein the composite phase change material has an effective thermal conductivity greater than 5 W/m-K.\n3. A thermal protection method mitigating catastrophic cell thermal runaway in lithium-ion battery enclosures.",
            "ipc_code": "H01M 10/65",
            "cpc_code": "H01M10/6554",
        },
        {
            "title": "Regenerative Braking and Kinetic Energy Recovery System Tailored for Electric Three-Wheeled Commercial Autorickshaws",
            "abstract": "An electric powertrain regenerative braking control system specifically architected for lightweight commercial electric three-wheelers (autorickshaws). The controller integrates a dual-stage bi-directional DC-DC converter coupled with a supercapacitor buffer module alongside a primary lithium iron phosphate (LFP) battery bank. During urban stop-and-go deceleration, braking torque request is dynamically apportioned between mechanical disc brakes and regenerative motor counter-electromotive force, diverting peak regenerative current surges into the supercapacitor to protect battery cycle life.",
            "claims": "1. A regenerative braking powertrain system for electric three-wheeled vehicles comprising: an electric traction motor; an electrochemical battery pack; a secondary supercapacitor buffer; a bi-directional converter; and a brake-by-wire controller routing deceleration regenerative currents preferentially into the supercapacitor buffer.\n2. The powertrain system of claim 1, wherein mechanical friction braking is phased in only when regenerative torque capacity is saturated.\n3. A method for maximizing electric autorickshaw driving range through kinetic energy capture and battery stress minimization.",
            "ipc_code": "B60L 7/18",
            "cpc_code": "B60L7/18",
        },
        {
            "title": "Blind-Spot Ultrasonic and Radar Detection System for Commercial Freight Trucks with Driver Audio Warnings",
            "abstract": "A blind-spot warning apparatus for heavy commercial freight transport vehicles operating in dense traffic corridors. The system comprises multiple millimeter-wave 77GHz radar transceivers combined with ultrasonic proximity sensors positioned along the tractor-trailer chassis perimeter. An active sensor fusion module filters roadside guardrails while tracking vulnerable road users such as two-wheelers and pedestrians within passenger-side blind spots, activating directed auditory directional tones and cabin pillar LED indicators.",
            "claims": "1. A blind-spot monitoring apparatus for commercial freight vehicles comprising: a plurality of side-mounted radar and ultrasonic sensor units; a vehicle speed sensor; and a warning controller generating audible alerts and visual indicator illumination when an adjacent object trajectory intersects the vehicle turning sweep angle.\n2. The apparatus of claim 1, wherein false alarms from stationary roadside barriers are suppressed via Doppler velocity thresholding.\n3. A method for commercial vehicle collision prevention during turn maneuvers.",
            "ipc_code": "B60Q 9/00",
            "cpc_code": "B60Q9/008",
        }
    ],
    "Energy & Clean Tech": [
        {
            "title": "Autonomous Dry-Cleaning Robotic System for Utility-Scale Solar Photovoltaic Panels with Dust Sensor Feedback",
            "abstract": "A waterless autonomous robotic cleaning apparatus for large-scale desert and semi-arid solar photovoltaic installations. The robot traverses photovoltaic strings using tracked polyurethane drive rollers and an edge-clamping suspension. Cleaning is executed via a dual counter-rotating microfiber roller brush assembly paired with a directional electrostatic dust expulsion air blade. Integrated optical soiling sensors assess panel transmittance before and after traversing, regulating travel velocity and brush rotational speed to maximize cleaning efficiency without micro-scratching anti-reflective glass coatings.",
            "claims": "1. A solar panel cleaning robot comprising: a mobile chassis configured to travel across inclined photovoltaic panel surfaces; dual counter-rotating dry microfiber brushes; an electrostatic dust repulsion blower; and an optical soiling sensor measuring glass surface reflectance to dynamically regulate travel speed.\n2. The robot of claim 1, powered by an onboard lithium battery recharged at an automated docking station positioned at the panel array terminus.\n3. A method for waterless photovoltaic soiling removal comprising measuring soiling thickness, adjusting brush torque, and propelling dislodged dust outward via laminar air knives.",
            "ipc_code": "H02S 40/10",
            "cpc_code": "H02S40/10",
        },
        {
            "title": "Solid-State Sodium-Ion Battery Cell with Composite Ceramic-Polymer Gel Electrolyte for Grid Storage",
            "abstract": "A non-flammable solid-state sodium-ion battery cell configured for stationary grid electrical energy storage. The cell comprises a hard carbon composite anode, a Prussian blue analogue cathode, and a flexible hybrid electrolyte membrane consisting of a NASICON-structured ceramic ion conductor dispersed in a crosslinked poly(vinylidene fluoride) gel matrix infused with sodium bis(fluorosulfonyl)imide salts. The cell delivers ionic conductivity exceeding 1 mS/cm at ambient temperature with remarkable electrochemical stability up to 4.8 volts.",
            "claims": "1. A solid-state sodium-ion battery cell comprising: a positive electrode containing a sodium iron cyanide Prussian blue analogue; a negative electrode comprising hard carbon; and a composite electrolyte membrane comprising ceramic NASICON nanoparticles embedded within a crosslinked polymer gel matrix.\n2. The battery cell of claim 1, operating safely without dendrite puncture over 3000 charge-discharge cycles.\n3. A method of manufacturing a composite solid sodium electrolyte via solvent casting and in-situ UV crosslinking.",
            "ipc_code": "H01M 10/054",
            "cpc_code": "H01M10/054",
        }
    ],
    "Manufacturing & Robotics": [
        {
            "title": "Collaborative Robotic Assembly Arm with Dual-Camera Vision and Dynamic Force-Torque Compliance",
            "abstract": "A multi-degree-of-freedom collaborative robotic manipulator engineered for high-precision microelectronics assembly. The arm incorporates six-axis strain gauge force-torque sensors at each articulated joint, an end-effector stereo macro camera, and an overhead wide-angle context camera. A real-time impedance control algorithm modulates joint stiffness, allowing human operators to manually guide component insertion while safeguarding workers through automatic torque-limited cessation upon unexpected physical contact.",
            "claims": "1. A collaborative robot arm system comprising: a robotic arm having a plurality of articulated rotary joints; a multi-axis force and torque sensor positioned at an end-effector; a stereo vision camera; and an impedance controller configured to adaptively soften joint trajectory compliance in response to contact forces detected during assembly.\n2. The system of claim 1, wherein human proximity triggers an automatic reduction in maximum permissible joint angular velocity.\n3. A robotic assembly method providing tactile feedback compensation for tight-tolerance component insertion.",
            "ipc_code": "B25J 9/16",
            "cpc_code": "B25J9/1638",
        },
        {
            "title": "In-Situ Thermal Pyrometric Defect Monitoring System for Laser Powder Bed Fusion Metal 3D Printing",
            "abstract": "An in-situ additive manufacturing quality assurance apparatus for laser powder bed fusion (LPBF) metal 3D printers. The system aligns a high-speed coaxial two-color infrared pyrometer and a complementary metal-oxide-semiconductor (CMOS) camera along the optical path of the scanning melting laser. Melt pool emissivity, cooling rate gradients, and spatters are analyzed at kilohertz sample frequencies by a field-programmable gate array (FPGA), dynamically modulating laser pulse power to eliminate porosity, lack-of-fusion voids, and keyhole defects.",
            "claims": "1. A monitoring system for laser powder bed fusion additive manufacturing comprising: an optical beam splitter positioned coaxially with a laser galvanometer scanner; a high-speed optical pyrometer measuring melt pool thermal radiation; and an active feedback controller adjusting laser output power in real time when melt pool temperature deviates from a target equilibrium.\n2. The system of claim 1, wherein keyhole vaporization anomalies are detected by analyzing thermal cooling rate slopes.\n3. A method for defect prevention during additive manufacturing of aerospace alloy components.",
            "ipc_code": "B22F 10/28",
            "cpc_code": "B22F10/28",
        }
    ],
    "Software & AI": [
        {
            "title": "Privacy-Preserving Federated Learning Architecture with Homomorphic Encryption for Multi-Hospital Clinical AI",
            "abstract": "A distributed federated machine learning framework enabling decentralized training of clinical diagnostic models across independent healthcare institutions without aggregating patient medical records. Each hospital node computes local neural network weight gradients on private electronic health data, encrypting model parameter updates using additively homomorphic encryption before dispatching them to a central parameter aggregation server. Secure multi-party aggregation and differential privacy noise perturbation ensure zero leakage of protected individual patient attributes.",
            "claims": "1. A federated learning computing system comprising: a plurality of edge clinical nodes executing local model training on private patient records; a cryptographic module applying additively homomorphic encryption to gradient parameter tensors; and a central aggregator calculating unified model weights without decrypting individual institution gradients.\n2. The system of claim 1, wherein differential privacy Laplacian noise is added to prevent membership inference attacks.\n3. A method for privacy-preserving medical model convergence across disjoint hospital databases.",
            "ipc_code": "G06F 21/62",
            "cpc_code": "G06F21/6245",
        },
        {
            "title": "Blockchain-Enabled Pharmaceutical Supply Chain Tracking System with Tamper-Evident Anti-Counterfeiting Cryptographic Tokens",
            "abstract": "An immutable decentralized supply chain verification architecture for tracking pharmaceutical drug consignments across manufacturing, distributor, and retail pharmacy tiers. Each serialized medication package is tagged with a physical tamper-evident micro-NFC tag bound cryptographically to an ERC-721 non-fungible token on an enterprise permissioned ledger. State transitions, temperature excursions during cold-chain transport, and transfer of custody signatures are permanently registered, allowing end consumers to authenticate medicine provenance via a smartphone scan.",
            "claims": "1. A pharmaceutical tracking system comprising: a cryptographic smart contract deployed on a distributed ledger; a plurality of serialized medication containers, each having an embedded tamper-evident near-field communication (NFC) chip storing a private key; and a verification gateway recording custody transfers onto said distributed ledger.\n2. The system of claim 1, wherein container seal breakage triggers physical disconnection of an antenna loop, invalidating the NFC authentication response.\n3. A method for anti-counterfeit drug verification from pharmaceutical manufacturer to dispensing retail pharmacist.",
            "ipc_code": "G06Q 10/08",
            "cpc_code": "G06Q10/0833",
        },
        {
            "title": "Automated Neural Network Architecture Search and Model Quantization for Resource-Constrained Edge Microcontrollers",
            "abstract": "A software framework for autonomous optimization and 4-bit integer quantization of deep convolutional and recurrent neural networks targeting ultra-low power microcontrollers. The framework evaluates latency, memory footprint, and classification fidelity on target silicon hardware models using reinforcement learning exploration. Post-search quantization-aware calibration applies learned step-size quantization parameters to weight matrices and activations, shrinking inference RAM consumption by up to eighty percent with negligible task accuracy degradation.",
            "claims": "1. A computer-implemented method for neural network optimization comprising: searching a neural architecture space constrained by hardware memory and latency limits of a target edge microcontroller; applying quantization-aware training to convert floating-point weight tensors into integer representations; and generating C-source runtime inference code.\n2. The method of claim 1, wherein weights are compressed to 4-bit and 8-bit integer formats.\n3. A non-transitory computer-readable medium storing instructions for executing autonomous microcontroller model deployment.",
            "ipc_code": "G06N 3/04",
            "cpc_code": "G06N3/045",
        }
    ]
}

SYNTHETIC_VARIATION_WORDS = [
    "Adaptive", "Modular", "Autonomous", "Hybrid", "Integrated", "High-Throughput",
    "Digital", "Embedded", "Low-Latency", "Intelligent", "Fault-Tolerant", "Optimized",
    "Multi-Channel", "Scalable", "Robust", "Precision", "Synchronized", "Dynamic"
]

def generate_demo_dataset(num_records=400, force_regenerate=False):
    """
    Generates approx 400 realistic synthetic Indian patent records across 8 domains.
    Caches to indian_patents_demo.csv.
    """
    if os.path.exists(DATA_FILE_PATH) and not force_regenerate:
        df = pd.read_csv(DATA_FILE_PATH)
        if len(df) >= 300:
            return df

    random.seed(42)
    np.random.seed(42)

    records = []
    # Base offices in India: 11 (Delhi), 21 (Mumbai), 31 (Kolkata), 41 (Chennai)
    offices = ["11", "21", "31", "41"]
    
    # Calculate records per domain
    per_domain = num_records // len(DOMAINS)
    remainder = num_records % len(DOMAINS)

    current_id = 100000

    for d_idx, domain in enumerate(DOMAINS):
        templates = DOMAIN_PATENT_TEMPLATES.get(domain, DOMAIN_PATENT_TEMPLATES["Healthcare"])
        n_domain_records = per_domain + (1 if d_idx < remainder else 0)

        for i in range(n_domain_records):
            base_tpl = templates[i % len(templates)]
            variant_num = i // len(templates)
            current_id += random.randint(1, 15)

            # Create Indian patent publication number: e.g. IN202141012345
            year = random.randint(2017, 2023)
            office = random.choice(offices)
            pub_num = f"IN{year}{office}0{current_id:05d}"

            # Filing date and publication date (approx 18 months later)
            filing_offset_days = random.randint(30, 300)
            filing_date = datetime(year, 1, 1) + timedelta(days=filing_offset_days)
            pub_offset_months = random.randint(12, 24)
            pub_date = filing_date + timedelta(days=pub_offset_months * 30)

            # Vary title and text slightly for realism across copies of templates
            prefix = ""
            if variant_num > 0:
                var_word = SYNTHETIC_VARIATION_WORDS[(i + variant_num) % len(SYNTHETIC_VARIATION_WORDS)]
                title = f"{var_word} {base_tpl['title']}"
                abstract = f"Disclosed herein is an improved {var_word.lower()} implementation of the invention. {base_tpl['abstract']} The system provides enhanced operational throughput under harsh environmental conditions."
                claims = f"{base_tpl['claims']}\n4. The system of claim 1, further comprising a {var_word.lower()} control module configured to calibrate sensor sensitivity."
            else:
                title = base_tpl["title"]
                abstract = base_tpl["abstract"]
                claims = base_tpl["claims"]

            num_claims = random.randint(6, 26)
            num_citations = random.randint(0, 20)
            num_inventors = random.randint(1, 5)

            records.append({
                "publication_number": pub_num,
                "title": title,
                "abstract": abstract,
                "claims": claims,
                "ipc_code": base_tpl["ipc_code"],
                "cpc_code": base_tpl["cpc_code"],
                "filing_date": filing_date.strftime("%Y-%m-%d"),
                "publication_date": pub_date.strftime("%Y-%m-%d"),
                "number_of_claims": num_claims,
                "number_of_citations": num_citations,
                "number_of_inventors": num_inventors,
                "domain": domain
            })

    df = pd.DataFrame(records)
    df = enrich_patent_dataset(df)
    # Ensure directory exists and save
    os.makedirs(os.path.dirname(DATA_FILE_PATH), exist_ok=True)
    df.to_csv(DATA_FILE_PATH, index=False)
    return df

def count_technical_terms(text: str) -> int:
    """Counts unique domain/technical terms (length >= 4, excluding boilerplate stopwords)."""
    words = re.findall(r"\b[a-zA-Z]{4,}\b", str(text).lower())
    tech_words = [w for w in words if w not in TECH_TERM_STOPWORDS]
    return len(set(tech_words))

def enrich_patent_dataset(df: pd.DataFrame, dataset_key: str = "real") -> pd.DataFrame:
    """
    Ensures the dataset contains all 7 specified regression features and the target NoveltyScore (0-100):
    Features:
      - number_of_claims
      - number_of_citations
      - number_of_inventors
      - patent_age
      - number_of_technical_terms
      - number_of_similar_patents
      - similarity_score
    Target:
      - novelty_score (0 to 100)
    """
    df = df.copy()
    cfg = DATASET_CONFIGS.get(dataset_key, DATASET_CONFIGS["real"])
    is_real = cfg["is_real"]
    cache_filename = cfg["embeddings_cache"]
    cache_path = os.path.join(MODELS_DIR, cache_filename)

    # 1. Patent age (years relative to 2026)
    pub_years = pd.to_datetime(df["publication_date"], errors="coerce").dt.year.fillna(2015 if is_real else 2021).astype(int)
    df["patent_age"] = np.maximum(1, 2026 - pub_years)

    # 2. Number of technical terms (extracted from title + primary claim)
    tech_counts = []
    for _, row in df.iterrows():
        claims_str = str(row.get("claims", ""))
        first_claim = claims_str[:450] if is_real else (claims_str.splitlines()[0] if claims_str else "")
        combined = f"{row.get('title', '')} {first_claim}"
        tech_counts.append(count_technical_terms(combined))
    df["number_of_technical_terms"] = tech_counts

    # 3. Similarity score & Number of similar patents (derived from SBERT corpus embeddings)
    embeddings = None
    if os.path.exists(cache_path):
        loaded_emb = np.load(cache_path)
        if loaded_emb.shape[0] == len(df):
            embeddings = loaded_emb

    if embeddings is None:
        from src.embeddings import generate_corpus_embeddings
        embeddings = generate_corpus_embeddings(df, cache_filename=cache_filename)

    sims = embeddings @ embeddings.T
    np.fill_diagonal(sims, -1.0)

    if is_real:
        sim_scores = np.clip(np.round(sims.max(axis=1), 4), 0.0, 1.0)
    else:
        # Exclude exact-template clones (>= 0.94) in synthetic demo corpus
        non_dup_sims = np.where(sims < 0.94, sims, -1.0)
        sim_scores = np.clip(np.round(non_dup_sims.max(axis=1), 4), 0.0, 1.0)

    num_similar = (sims >= 0.45).sum(axis=1).astype(int)

    df["similarity_score"] = sim_scores
    df["number_of_similar_patents"] = num_similar

    # 4. Target: NoveltyScore (0-100) grounded in prior-art overlap & technical richness
    rng = np.random.default_rng(42)
    if is_real:
        raw_score = (
            90.0
            - 52.0 * df["similarity_score"].values
            - 0.75 * df["number_of_similar_patents"].values
            - 0.15 * df["number_of_citations"].values
            - 0.55 * df["patent_age"].values
            + 0.30 * df["number_of_technical_terms"].values
            + 0.18 * df["number_of_claims"].values
            + 0.85 * df["number_of_inventors"].values
            + rng.normal(0.0, 3.8, size=len(df))
        )
    else:
        raw_score = (
            88.0
            - 55.0 * df["similarity_score"].values
            - 0.70 * df["number_of_similar_patents"].values
            - 0.65 * df["number_of_citations"].values
            - 0.90 * df["patent_age"].values
            + 0.45 * df["number_of_technical_terms"].values
            + 0.35 * df["number_of_claims"].values
            + 1.10 * df["number_of_inventors"].values
            + rng.normal(0.0, 3.8, size=len(df))
        )
    df["novelty_score"] = np.round(np.clip(raw_score, 0.0, 100.0), 2)

    return df

def load_patent_dataset(dataset_key: str = "real"):
    """Loads the requested patent dataset ('real', 'global', or 'demo'), ensuring all regression columns exist."""
    cfg = DATASET_CONFIGS.get(dataset_key)
    if cfg and os.path.exists(cfg["csv_path"]):
        csv_path = cfg["csv_path"]
    else:
        dataset_key = "demo"
        csv_path = DATA_FILE_PATH
        if not os.path.exists(csv_path):
            return generate_demo_dataset()

    df = pd.read_csv(csv_path)
    required_cols = set(REGRESSION_FEATURE_COLS + [REGRESSION_TARGET_COL])
    if not required_cols.issubset(set(df.columns)):
        df = enrich_patent_dataset(df, dataset_key=dataset_key)
        df.to_csv(csv_path, index=False)
    return df

def get_dataset_stats(df=None, dataset_key: str = "real"):
    """Computes summary statistics and distributions for UI display."""
    if df is None:
        df = load_patent_dataset(dataset_key=dataset_key)

    numeric_cols = [c for c in REGRESSION_FEATURE_COLS + [REGRESSION_TARGET_COL] if c in df.columns]
    desc = df[numeric_cols].describe().T
    desc["skewness"] = df[numeric_cols].skew().round(4)
    desc["missing"] = df[numeric_cols].isnull().sum()

    if dataset_key == "real":
        disclaimer = f"REAL DATASET — {len(df)} published US full-text patents from Google Patents Public Data (NoveltyScore 0–100 derived for ML regression)."
    elif dataset_key == "global":
        disclaimer = f"INTERNATIONAL REAL DATASET — {len(df)} published CN & JP patents with English titles/abstracts from Google Patents Public Data (NoveltyScore 0–100 derived for ML regression)."
    else:
        disclaimer = "DEMO DATASET — synthetic Indian patent-like data for academic ML demonstration"

    stats = {
        "total_records": len(df),
        "total_columns": len(df.columns),
        "columns": list(df.columns),
        "domains": df["domain"].value_counts().to_dict(),
        "missing_values": df.isnull().sum().to_dict(),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "citations_mean": round(float(df["number_of_citations"].mean()), 2),
        "claims_mean": round(float(df["number_of_claims"].mean()), 2),
        "inventors_mean": round(float(df["number_of_inventors"].mean()), 2),
        "novelty_score_mean": round(float(df["novelty_score"].mean()), 2) if "novelty_score" in df.columns else 0.0,
        "similarity_mean": round(float(df["similarity_score"].mean()), 4) if "similarity_score" in df.columns else 0.0,
        "numeric_summary_df": desc.round(4),
        "min_filing_year": int(pd.to_datetime(df["filing_date"], errors="coerce").dt.year.dropna().min()),
        "max_filing_year": int(pd.to_datetime(df["filing_date"], errors="coerce").dt.year.dropna().max()),
        "disclaimer": disclaimer
    }
    return stats

if __name__ == "__main__":
    for key in ["real", "demo"]:
        df = load_patent_dataset(key)
        print(f"[{key}] Loaded {len(df)} records")
        print(get_dataset_stats(df, key)["numeric_summary_df"])
