"""Small desktop front end. All Tk calls run on the main thread."""
from pathlib import Path
from queue import Queue, Empty
from threading import Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk


def launch(parse,export,smoke=None):
    root=tk.Tk()
    if smoke:
        root.withdraw()
    root.title('高光谱影像 → MAT')
    pane=ttk.Frame(root,padding=24)
    pane.pack(fill='both',expand=True)
    pane.columnconfigure(1,weight=1)
    ttk.Label(pane,text='高光谱影像转 MAT',font=('Microsoft YaHei UI',16,'bold')).grid(
        row=0,columnspan=4,sticky='w',pady=(0,10))
    paths=[tk.StringVar() for _ in range(3)]
    all_bands=tk.BooleanVar()
    status=tk.StringVar(value='标签留空时将生成同尺寸全零 map。')
    queue=Queue()
    controls=[]
    busy=False

    def pick(i):
        if i==2:
            value=filedialog.askdirectory(title='选择保存位置')
        else:
            ext='*.dat *.hdr *.img *.tif *.tiff *.bsq *.bip *.bil *.bin'
            if i==1:
                ext+=' *.mat *.png *.xml'
            value=filedialog.askopenfilename(filetypes=[('影像或标签',ext),('所有文件','*')])
        if value:
            paths[i].set(value)
            if i==0 and not paths[2].get():
                paths[2].set(str(Path(value).parent/'MAT'))

    for i,title in enumerate(('高光谱数据','标签（可选）','保存位置')):
        ttk.Label(pane,text=title).grid(row=i+1,column=0,sticky='w',pady=9)
        entry=ttk.Entry(pane,textvariable=paths[i],width=55)
        entry.grid(row=i+1,column=1,sticky='ew',padx=10)
        button=ttk.Button(pane,text='浏览…',command=lambda k=i:pick(k))
        button.grid(row=i+1,column=2)
        controls.extend([button,entry])
    check=ttk.Checkbutton(pane,text='保留全部波段（默认去除 BBL 坏波段、空波段、常量和 −0.01 占位波段）',
                          variable=all_bands)
    check.grid(row=4,columnspan=3,sticky='w',pady=(15,6))
    controls.append(check)
    ttk.Label(pane,text='按影像名新建子目录。超大数据按行分块，兼容 MAT v5 标签编辑器。').grid(
        row=5,columnspan=3,sticky='w')
    bar=ttk.Progressbar(pane,mode='indeterminate')
    bar.grid(row=6,columnspan=3,sticky='ew',pady=15)
    ttk.Label(pane,textvariable=status,wraplength=480).grid(row=7,columnspan=2,sticky='w')

    def worker(args):
        try:
            info=export(args,lambda line:queue.put(('progress',line)))
            queue.put(('done',f'已保存 {len(info)} 个文件，保留 {info[0]["shape"][2]} 个波段。\n{args.output.parent}'))
        except Exception as exc:
            queue.put(('error',str(exc)))

    def poll():
        nonlocal busy
        try:
            while True:
                kind,msg=queue.get_nowait()
                status.set(msg)
                if kind!='progress':
                    bar.stop()
                    busy=False
                    for control in controls:
                        control.configure(state='normal')
                    if kind=='error':
                        messagebox.showerror('转换失败',msg)
                    else:
                        messagebox.showinfo('转换完成',msg)
                    return
        except Empty:
            root.after(100,poll)

    def start():
        nonlocal busy
        src,labels,dest=[x.get().strip().strip('"') for x in paths]
        if not Path(src).is_file() or not dest or (labels and not Path(labels).is_file()):
            messagebox.showerror('检查输入','请选择有效的影像、标签（可选）和保存位置。')
            return
        stem=Path(src).stem
        args=parse([src,str(Path(dest)/stem/(stem+'.mat'))]+(['--labels',labels] if labels else [])
                   +(['--keep-all'] if all_bands.get() else []))
        busy=True
        for control in controls:
            control.configure(state='disabled')
        bar.start()
        Thread(target=worker,args=(args,),daemon=True).start()
        poll()

    run=ttk.Button(pane,text='开始转换',command=start)
    controls.append(run)
    run.grid(row=7,column=2)
    root.protocol('WM_DELETE_WINDOW',lambda: messagebox.showinfo('正在保存','请等待转换结束。') if busy else root.destroy())
    if smoke:
        root.update()
        root.destroy()
        Path(smoke).write_text('OK',encoding='ascii')
    else:
        root.mainloop()

